"""Comprehensive Unsupervised & Calibration-Based Baselines for UCI and Corn.

Strictly adheres to the leakage-free evaluation protocol of ylim33/dcae_autoencoder_implementation:
- Zero target labels are ever accessed during training, preprocessing, or model selection.
- Evaluates across seeds [0, 1, 2, 3, 4].
- UCI: Batch 1 (source) -> Batches 2..10 (target), reporting both full-batch accuracy
  and accuracy excluding calibration indices (for exact parity with paired DCAE).
- Corn: Master m5 -> Slaves mp5, mp6, 4-fold independent cross-validation across
  moisture, oil, protein, and starch (RMSE in original physical units).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import scipy.linalg as la
import torch
from torch import nn
from torch.nn import functional as F

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score

from dcae.models import StackedAutoencoder
from dcae.training import pretrain, fine_tune
from dcae.data import load_uci, load_corn, corn_split, as_tensor


# ---------------------------------------------------------------------------
# Classical Domain Adaptation Transforms (Zero Target Labels, Zero Pairs)
# ---------------------------------------------------------------------------

def coral_align(Xs: np.ndarray, Xt: np.ndarray, reg: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """CORAL (Sun et al., AAAI 2016): align mean and second-order covariance."""
    ms = Xs.mean(axis=0, keepdims=True)
    mt = Xt.mean(axis=0, keepdims=True)
    Xs_c = Xs - ms
    Xt_c = Xt - mt
    d = Xs.shape[1]
    Cs = (Xs_c.T @ Xs_c) / max(len(Xs) - 1, 1) + reg * np.eye(d)
    Ct = (Xt_c.T @ Xt_c) / max(len(Xt) - 1, 1) + reg * np.eye(d)
    # Matrix square roots via symmetric eigendecomposition
    es, Us = la.eigh(Cs)
    et, Ut = la.eigh(Ct)
    es = np.maximum(es, 1e-8)
    et = np.maximum(et, 1e-8)
    Cs_inv_sqrt = (Us * (es ** -0.5)) @ Us.T
    Ct_sqrt = (Ut * (et ** 0.5)) @ Ut.T
    Xs_aligned = Xs_c @ Cs_inv_sqrt @ Ct_sqrt
    return Xs_aligned, Xt_c


def subspace_alignment(Xs: np.ndarray, Xt: np.ndarray, k: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Subspace Alignment (Fernando et al., ICCV 2013)."""
    ms = Xs.mean(axis=0, keepdims=True)
    mt = Xt.mean(axis=0, keepdims=True)
    Xs_c = Xs - ms
    Xt_c = Xt - mt
    _, _, Vts = la.svd(Xs_c, full_matrices=False)
    _, _, Vtt = la.svd(Xt_c, full_matrices=False)
    k = min(k, Vts.shape[0], Vtt.shape[0])
    Ps = Vts[:k].T  # (D, k)
    Pt = Vtt[:k].T  # (D, k)
    M = Ps.T @ Pt   # optimal Frobenius basis alignment
    Zs = (Xs_c @ Ps) @ M
    Zt = Xt_c @ Pt
    return Zs, Zt


def snv_transform(X: np.ndarray) -> np.ndarray:
    """Standard Normal Variate (SNV): classic per-spectrum scatter/baseline removal."""
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (X - mean) / std


# ---------------------------------------------------------------------------
# Deep Unsupervised Domain Adaptation Baseline: DANN & DeepCORAL
# ---------------------------------------------------------------------------

class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


class DANNNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, bottleneck_dim: int = 32,
                 num_outputs: int = 6, task: str = 'classification'):
        super().__init__()
        self.task = task
        self.feat = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
        )
        self.head = nn.Linear(bottleneck_dim, num_outputs)
        self.disc = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, x, alpha: float = 0.0):
        z = self.feat(x)
        out = self.head(z)
        d_out = self.disc(_GradReverse.apply(z, alpha))
        return out, d_out, z


def train_dann(Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray, seed: int,
               task: str = 'classification', epochs: int = 200, lr: float = 1e-3,
               hidden_dim: int = 64, bottleneck_dim: int = 32) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    xs_t = torch.tensor(Xs, dtype=torch.float32)
    xt_t = torch.tensor(Xt, dtype=torch.float32)
    if task == 'classification':
        ys_t = torch.tensor(ys, dtype=torch.long)
        n_out = int(ys.max()) + 1
    else:
        ys_t = torch.tensor(ys, dtype=torch.float32)
        n_out = ys.shape[1]

    model = DANNNet(Xs.shape[1], hidden_dim=hidden_dim, bottleneck_dim=bottleneck_dim,
                    num_outputs=n_out, task=task)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    for ep in range(epochs):
        p = ep / max(epochs - 1, 1)
        alpha = float(2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0) * 0.3
        # Subsample or full batch (datasets are <= 3600 rows, full batch is super fast & clean)
        out_s, dom_s, zs = model(xs_t, alpha)
        _, dom_t, zt = model(xt_t, alpha)
        if task == 'classification':
            loss_sup = F.cross_entropy(out_s, ys_t)
        else:
            loss_sup = F.mse_loss(out_s, ys_t)
        dom_loss = (
            F.cross_entropy(dom_s, torch.zeros(len(xs_t), dtype=torch.long)) +
            F.cross_entropy(dom_t, torch.ones(len(xt_t), dtype=torch.long))
        ) * 0.5
        loss = loss_sup + 0.5 * dom_loss
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    with torch.inference_mode():
        pred_t, _, _ = model(xt_t, 0.0)
        if task == 'classification':
            return pred_t.argmax(dim=1).numpy()
        return pred_t.numpy()


# ---------------------------------------------------------------------------
# Run All UCI Baselines (Seeds 0..4)
# ---------------------------------------------------------------------------

def run_uci_baselines(data_path: Path, out_dir: Path, seeds=(0, 1, 2, 3, 4)):
    out_dir.mkdir(parents=True, exist_ok=True)
    x_list, y_list, _, _, masks, _ = load_uci(data_path, budget=10)
    Xs = x_list[0].numpy()
    ys = y_list[0]

    results = {}

    # 1. Deterministic baselines (Raw LR, CORAL+LR, SA+LR)
    for name in ['raw_lr', 'coral_lr', 'sa_lr']:
        batch_accs = {}
        batch_accs_excl = {}
        for batch in range(2, 11):
            b = batch - 1
            Xt = x_list[b].numpy()
            yt = y_list[b]
            mask = masks[b - 1]
            if name == 'raw_lr':
                Z_tr, Z_te = Xs, Xt
            elif name == 'coral_lr':
                Z_tr, Z_te = coral_align(Xs, Xt, reg=1e-2)
            elif name == 'sa_lr':
                Z_tr, Z_te = subspace_alignment(Xs, Xt, k=20)
            clf = OneVsRestClassifier(LogisticRegression(solver='liblinear', C=1.0, max_iter=2000))
            clf.fit(Z_tr, ys)
            pred = clf.predict(Z_te)
            batch_accs[str(batch)] = float(accuracy_score(yt, pred))
            batch_accs_excl[str(batch)] = float(accuracy_score(yt[mask], pred[mask]))
        results[name] = {
            'mean_accuracy': float(np.mean(list(batch_accs.values()))),
            'seed_sd': 0.0,
            'mean_accuracy_excluding_calibration': float(np.mean(list(batch_accs_excl.values()))),
            'per_batch_accuracy': batch_accs,
        }
        print(f"[UCI {name}] mean_acc={results[name]['mean_accuracy']:.4%}")

    # 2. Stochastic neural baselines across 5 seeds: SAE (DCAE at budget=0) & DANN
    for name in ['sae_b0', 'dann_b0']:
        seed_means = []
        seed_excl = []
        per_batch = {str(b): [] for b in range(2, 11)}
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if name == 'sae_b0':
                sae = StackedAutoencoder()
                pretrain(sae, x_list[0], steps=400)
                fine_tune(sae, x_list[0], torch.tensor(ys), steps=1000)
                with torch.inference_mode():
                    zs = sae.encode(x_list[0]).numpy()
                clf = OneVsRestClassifier(LogisticRegression(solver='liblinear', C=1.0, max_iter=2000))
                clf.fit(zs, ys)

            b_accs, b_excls = [], []
            for batch in range(2, 11):
                b = batch - 1
                yt = y_list[b]
                mask = masks[b - 1]
                if name == 'sae_b0':
                    with torch.inference_mode():
                        zt = sae.encode(x_list[b]).numpy()
                    pred = clf.predict(zt)
                else:
                    pred = train_dann(Xs, ys, x_list[b].numpy(), seed=seed * 100 + batch,
                                      task='classification', epochs=200)
                acc = float(accuracy_score(yt, pred))
                acc_ex = float(accuracy_score(yt[mask], pred[mask]))
                b_accs.append(acc)
                b_excls.append(acc_ex)
                per_batch[str(batch)].append(acc)
            seed_means.append(float(np.mean(b_accs)))
            seed_excl.append(float(np.mean(b_excls)))
            print(f"[UCI {name}] seed={seed} mean_acc={seed_means[-1]:.4%}", flush=True)

        results[name] = {
            'mean_accuracy': float(np.mean(seed_means)),
            'seed_sd': float(np.std(seed_means, ddof=1)),
            'per_seed_accuracy': seed_means,
            'mean_accuracy_excluding_calibration': float(np.mean(seed_excl)),
            'per_batch_accuracy': {k: float(np.mean(v)) for k, v in per_batch.items()},
        }
        print(f"[UCI {name} SUMMARY] {results[name]['mean_accuracy']:.4%} ± {results[name]['seed_sd']:.4%}")

    (out_dir / 'uci_uda_baselines.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    return results


# ---------------------------------------------------------------------------
# Run All Corn Baselines (Seeds 0..4, 4-fold CV)
# ---------------------------------------------------------------------------

def run_corn_baselines(data_path: Path, out_dir: Path, seeds=(0, 1, 2, 3, 4), x_scaling='source-train'):
    out_dir.mkdir(parents=True, exist_ok=True)
    raw, targets, transfer_indices = load_corn(data_path)
    results = {}

    # 1. Deterministic baselines: Raw Ridge, SNV+Ridge, CORAL+Ridge, SA+Ridge, Paired DS (B=7)
    for name in ['raw_ridge', 'snv_ridge', 'coral_ridge', 'sa_ridge', 'ds_b7']:
        predictions = np.zeros((2, 80, 4))
        for fold in range(4):
            train, test, cal = corn_split(transfer_indices, fold, budget=7)
            if name == 'snv_ridge':
                proc = [snv_transform(v) for v in raw]
            else:
                proc = raw
            scaler = StandardScaler().fit(
                np.vstack(proc) if x_scaling == 'all-unlabelled' else proc[0][train]
            )
            xs = [scaler.transform(v) / 2.0 for v in proc]

            for dev in [1, 2]:
                if name in ('raw_ridge', 'snv_ridge'):
                    Z_tr, Z_te = xs[0][train], xs[dev][test]
                elif name == 'coral_ridge':
                    # Fit CORAL using unlabeled slave spectra (zero target labels!)
                    Z_tr, Z_all_dev = coral_align(xs[0][train], xs[dev], reg=1e-1)
                    Z_te = Z_all_dev[test]
                elif name == 'sa_ridge':
                    Z_tr, Z_all_dev = subspace_alignment(xs[0][train], xs[dev], k=15)
                    Z_te = Z_all_dev[test]
                elif name == 'ds_b7':
                    # Direct Standardization using 7 paired transfer samples
                    S_cal = xs[dev][cal]  # (7, 700)
                    M_cal = xs[0][cal]    # (7, 700)
                    # Ridge-regularized DS transformation matrix F: S_cal @ F ≈ M_cal
                    reg_ds = Ridge(alpha=1.0, fit_intercept=True).fit(S_cal, M_cal)
                    Z_tr = xs[0][train]
                    Z_te = reg_ds.predict(xs[dev][test])

                reg = Ridge(alpha=1.0).fit(Z_tr, targets[train])
                predictions[dev - 1, test] = reg.predict(Z_te)

        rmse = np.sqrt(np.mean((predictions - targets[None]) ** 2, axis=1))
        results[name] = {
            'mean_rmse': float(rmse.mean()),
            'seed_sd': 0.0,
            'per_device_property_rmse': rmse.tolist(),
            'per_device_mean_rmse': rmse.mean(axis=1).tolist(),
        }
        print(f"[Corn {x_scaling} {name}] mean_rmse={results[name]['mean_rmse']:.4f} per_dev={rmse.mean(1).round(4).tolist()}")

    # 2. Stochastic baselines across 5 seeds: SAE+Ridge (DCAE degenerated at B=0), DANN-Reg (B=0), DCAE (B=2, 4)
    for name in ['sae_b0', 'dann_b0']:
        seed_rmses = []
        all_rmse_mats = []
        for seed in seeds:
            predictions = np.zeros((2, 80, 4))
            for fold in range(4):
                torch.manual_seed(seed * 100 + fold)
                np.random.seed(seed * 100 + fold)
                train, test, _ = corn_split(transfer_indices, fold, budget=7)
                scaler = StandardScaler().fit(
                    np.vstack(raw) if x_scaling == 'all-unlabelled' else raw[0][train]
                )
                y_scaler = StandardScaler().fit(targets[train])
                x_t = [as_tensor(scaler.transform(v) / 2.0) for v in raw]
                y_t = as_tensor(y_scaler.transform(targets[train]))
                all_x = torch.cat(x_t)

                if name == 'sae_b0':
                    sae = StackedAutoencoder(700, hidden=(15,), outputs=4,
                                             activation='linear', task='regression')
                    pretrain(sae, all_x, steps=400, lr=0.001, l2=0.001)
                    fine_tune(sae, x_t[0][train], y_t, steps=1000, l2=0.0001)
                    with torch.inference_mode():
                        z_tr = sae.encode(x_t[0][train]).numpy()
                    reg = Ridge(alpha=1.0).fit(z_tr, targets[train])
                    for dev in [1, 2]:
                        with torch.inference_mode():
                            z_te = sae.encode(x_t[dev][test]).numpy()
                        predictions[dev - 1, test] = reg.predict(z_te)
                else:
                    for dev in [1, 2]:
                        pred_scaled = train_dann(
                            x_t[0][train].numpy(), y_t.numpy(), x_t[dev].numpy(),
                            seed=seed * 100 + fold * 10 + dev, task='regression',
                            epochs=250, hidden_dim=64, bottleneck_dim=16
                        )
                        predictions[dev - 1, test] = y_scaler.inverse_transform(pred_scaled[test])

            rmse = np.sqrt(np.mean((predictions - targets[None]) ** 2, axis=1))
            all_rmse_mats.append(rmse)
            seed_rmses.append(float(rmse.mean()))
            print(f"[Corn {x_scaling} {name}] seed={seed} mean_rmse={seed_rmses[-1]:.4f}", flush=True)

        mean_mat = np.mean(all_rmse_mats, axis=0)
        results[name] = {
            'mean_rmse': float(np.mean(seed_rmses)),
            'seed_sd': float(np.std(seed_rmses, ddof=1)),
            'per_seed_rmse': seed_rmses,
            'per_device_property_rmse': mean_mat.tolist(),
            'per_device_mean_rmse': mean_mat.mean(axis=1).tolist(),
        }
        print(f"[Corn {x_scaling} {name} SUMMARY] {results[name]['mean_rmse']:.4f} ± {results[name]['seed_sd']:.4f}")

    (out_dir / f'corn_uda_baselines_{x_scaling}.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    return results


if __name__ == '__main__':
    root = Path(r'C:\Users\yaolima\.gemini\antigravity\scratch\TransDCAE_Paper')
    run_corn_baselines(root / 'data/cornData.mat', root / 'results/uda_baselines', x_scaling='source-train')
    run_corn_baselines(root / 'data/cornData.mat', root / 'results/uda_baselines', x_scaling='all-unlabelled')
    run_uci_baselines(root / 'data/UciData.mat', root / 'results/uda_baselines')
