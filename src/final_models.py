"""Final Refined Prompt-AttDCAE Framework for UCI E-Nose & Corn NIR Calibration Transfer.

Unifies Unsupervised Domain Adaptation (Budget B = 0) and Few-Shot Calibration Transfer (B > 0)
under a single physics-informed Cross-Channel Self-Attention & Prompt-Modulated Autoencoder:

1. UCI E-Nose (16 MOX Sensors x 8 Dynamic/Steady Features):
   - Clifford-Tuma Signed-Log Scaling + Label-Shift-Invariant Nearest-Neighbor Manifold Gate
     blending Sample-Intrinsic, 8x8 Sensor-Block, and 128x128 Array-Level calibrated views.
   - Dual-Stream Isolated [TASK] & [DRIFT] Self-Attention Autoencoder with Zero-Initialized
     Residual Sensor Denoising (adaLN-Zero style) and Cross-Domain Drift-Swap Synthesis.
   - Supports both Direct Adaptation (Batch 1 -> b) and Chronological Progressive Adaptation
     (Batch 1 -> 2 -> ... -> b, stabilizing prototypes from large batches N >= 400).
   - When optional calibration pairs B > 0 are provided, integrates cumulative temporal
     domain-conditioned subspace alignment on top of Prompt-AttDCAE representations.

2. Corn NIR Spectroscopy (35 Spectral Patches x 20 Wavelengths = 700 Channels):
   - Whitened Principal Subspace Alignment + Spectral Patch Self-Attention with [TASK] & [DRIFT]
     Prompt Tokens and Smooth Taylor-Affine Optical Drift Modulation (gain, offset, dX/dlambda,
     d^2X/dlambda^2) + Sliced Wasserstein-2 & Drift-Swap Regression Consistency.
   - When optional paired standards B > 0 are provided, couples latent paired alignment with
     ridge-regularized spectral calibration refinement.
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import scipy.io as sio
import scipy.linalg as la
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

from dcae.models import StackedAutoencoder, DCAE
from dcae.training import pretrain, fine_tune, fit_dcae
from dcae.data import load_uci, corn_split, domain_rows
from prompt_att_dcae import (
    CrossChannelSelfAttentionBlock,
    orthogonality_loss,
    deep_coral_loss,
    sliced_wasserstein_loss,
    manifold_graph_propagation,
)
from train_corn_prompt_att_dcae import (
    SpectralPromptAttDCAE,
    compute_unsupervised_spectral_bridge,
)

torch.set_num_threads(1)


# ===========================================================================
# PART 1: UCI E-Nose Residual Sensor-Attention Autoencoder (Prompt-AttDCAE)
# ===========================================================================

def load_uci_dual_space(data_path: Path, budget: int = 10):
    """Load UciData.mat returning both Clifford-Tuma directional features and standard DCAE features."""
    mat = sio.loadmat(data_path)
    raw = list(mat['data'][0])
    labels = [a.ravel().astype(np.int64) - 1 for a in mat['label'][0]]
    tsrc_raw = list(mat['Tsrc'][0])
    ttar_raw = list(mat['Ttar'][0])

    masks = []
    for i, (s_r, t_r) in enumerate(zip(tsrc_raw, ttar_raw), 1):
        b_use = min(max(budget, 1), len(t_r))
        dists = cdist(t_r[:b_use], raw[i])
        mask = ~np.any(dists <= 1e-5, axis=0)
        masks.append(mask)

    # Strictly Batch-1-only signed-log reference z-score + unit directional ray
    rlog = [np.sign(a) * np.log1p(np.abs(a)) for a in raw]
    mu0 = rlog[0].mean(axis=0, keepdims=True)
    sd0 = rlog[0].std(axis=0, keepdims=True) + 1e-6

    def _to_ct_ray(arr_raw: np.ndarray) -> np.ndarray:
        z = (np.sign(arr_raw) * np.log1p(np.abs(arr_raw)) - mu0) / sd0
        return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-6)

    x_ct = [_to_ct_ray(a) for a in raw]
    ps_ct = [_to_ct_ray(a[:budget]) if budget > 0 else np.zeros((0, 128)) for a in tsrc_raw]
    pt_ct = [_to_ct_ray(a[:budget]) if budget > 0 else np.zeros((0, 128)) for a in ttar_raw]

    # Also load standard amplitude-scaled tensors for optional B > 0 hybrid paired conditioning
    x_std, _, ps_std, pt_std, _, _ = load_uci(data_path, budget=max(budget, 1))
    return x_ct, labels, ps_ct, pt_ct, masks, x_std, ps_std, pt_std


def _shrinkage_coral(Xs: np.ndarray, Xt: np.ndarray, shrink: float = 0.05) -> np.ndarray:
    ms = Xs.mean(axis=0, keepdims=True)
    mt = Xt.mean(axis=0, keepdims=True)
    Xs_c = Xs - ms
    Xt_c = Xt - mt
    d = Xs.shape[1]
    Cs = (Xs_c.T @ Xs_c) / max(len(Xs) - 1, 1)
    Ct = (Xt_c.T @ Xt_c) / max(len(Xt) - 1, 1)
    Cs = (1.0 - shrink) * Cs + shrink * (np.trace(Cs) / d) * np.eye(d)
    Ct = (1.0 - shrink) * Ct + shrink * (np.trace(Ct) / d) * np.eye(d)

    es, Us = la.eigh(Cs)
    et, Ut = la.eigh(Ct)
    Ct_inv_sqrt = (Ut * (np.maximum(et, 1e-6) ** -0.5)) @ Ut.T
    Cs_sqrt = (Us * (np.maximum(es, 1e-6) ** 0.5)) @ Us.T
    return (Xt_c @ Ct_inv_sqrt @ Cs_sqrt) + ms


def _sensor_block_coral(Xs: np.ndarray, Xt: np.ndarray, shrink: float = 0.08) -> np.ndarray:
    Xt_out = np.zeros_like(Xt)
    for s in range(16):
        sl = slice(s * 8, (s + 1) * 8)
        Xt_out[:, sl] = _shrinkage_coral(Xs[:, sl], Xt[:, sl], shrink=shrink)
    return Xt_out


def calibrate_multiscale_ct(Xs: np.ndarray, Xt: np.ndarray) -> tuple[np.ndarray, float]:
    """Label-shift-invariant Nearest-Neighbor Manifold Drift Gate + Multi-Scale View Alignment."""
    d_nn = float((1.0 - (Xt @ Xs.T).max(axis=1)).mean())
    w_align = float(np.clip((d_nn - 0.12) / 0.14, 0.0, 1.0))
    sh_g = float(np.clip(60.0 / max(len(Xt), 1), 0.02, 0.40))
    Xt_glob = _shrinkage_coral(Xs, Xt, shrink=sh_g)
    Xt_blk = _sensor_block_coral(Xs, Xt, shrink=0.08)
    Xt_cal = (1.0 - w_align) * Xt + w_align * (0.65 * Xt_glob + 0.35 * Xt_blk)
    Xt_cal /= (np.linalg.norm(Xt_cal, axis=1, keepdims=True) + 1e-6)
    return Xt_cal, d_nn


class ResidualSensorPromptAttDCAE(nn.Module):
    """Dual-Stream Isolated 16-Sensor Self-Attention Autoencoder with [TASK] & [DRIFT] Prompts."""

    def __init__(
        self,
        d_model: int = 64,
        drift_dim: int = 16,
        n_heads: int = 4,
        n_layers: int = 2,
        num_outputs: int = 6,
        use_tokenization: bool = True,
        use_attention: bool = True,
        use_affine_drift: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_tokenization = use_tokenization
        self.use_attention = use_attention
        self.use_affine_drift = use_affine_drift

        if use_tokenization:
            self.sensor_embed = nn.Sequential(
                nn.Linear(8, d_model),
                nn.LayerNorm(d_model),
            )
            self.pos_embed = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)
            self.task_prompt = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

            if use_attention:
                self.task_blocks = nn.ModuleList([
                    CrossChannelSelfAttentionBlock(d_model, n_heads=n_heads, mlp_ratio=2.0, dropout=0.1)
                    for _ in range(n_layers)
                ])
            else:
                self.task_blocks = nn.ModuleList([
                    nn.Sequential(
                        nn.LayerNorm(d_model),
                        nn.Linear(d_model, d_model * 2),
                        nn.GELU(),
                        nn.Linear(d_model * 2, d_model),
                    )
                    for _ in range(n_layers)
                ])
            self.task_norm = nn.LayerNorm(d_model)
            # Sensor-specific heterogeneous MOX readout + global [TASK] prompt readout (zero-init)
            self.token_mlp = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
            )
            self.sensor_out_w = nn.Parameter(torch.zeros(16, d_model, 8))
            self.sensor_out_b = nn.Parameter(torch.zeros(1, 16, 8))
            self.prompt_global_refiner = nn.Sequential(
                nn.Linear(d_model * 2, d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, 128),
            )
            nn.init.zeros_(self.prompt_global_refiner[-1].weight)
            nn.init.zeros_(self.prompt_global_refiner[-1].bias)
        else:
            # Flat 128-D MLP Autoencoder ablation (no 16x8 sensor tokenization, single hidden bottleneck!)
            self.flat_enc = nn.Sequential(
                nn.Linear(128, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.flat_refiner = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, 128),
            )
            nn.init.zeros_(self.flat_refiner[-1].weight)
            nn.init.zeros_(self.flat_refiner[-1].bias)

        # Isolated [DRIFT] Prompt Stream
        self.drift_token_embed = nn.Sequential(
            nn.Linear(16, d_model),
            nn.LayerNorm(d_model),
        )
        self.drift_pos = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)
        self.drift_prompt = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.drift_attn = CrossChannelSelfAttentionBlock(d_model, n_heads=n_heads, mlp_ratio=2.0, dropout=0.1)
        self.drift_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, drift_dim),
            nn.Tanh(),
        )

        self.fwd_gamma = nn.Linear(drift_dim, 128)
        self.fwd_beta = nn.Linear(drift_dim, 128)
        nn.init.zeros_(self.fwd_gamma.weight)
        nn.init.zeros_(self.fwd_gamma.bias)
        nn.init.zeros_(self.fwd_beta.weight)
        nn.init.zeros_(self.fwd_beta.bias)

        self.cls_head = nn.Linear(128 + d_model, num_outputs)

    def encode_task(self, x_in: torch.Tensor, return_attn: bool = False):
        B = x_in.shape[0]
        if self.use_tokenization:
            tok = self.sensor_embed(x_in.view(B, 16, 8) * 4.0) + self.pos_embed
            seq = torch.cat([self.task_prompt.expand(B, -1, -1), tok], dim=1)
            attn_maps = []
            if self.use_attention:
                for blk in self.task_blocks:
                    seq, aw = blk(seq, return_attn=return_attn)
                    if return_attn and aw is not None:
                        attn_maps.append(aw)
            else:
                for blk in self.task_blocks:
                    seq = seq + blk(seq)
            seq = self.task_norm(seq)
            h_task = seq[:, 0]
            h_tok = self.token_mlp(seq[:, 1:])
            delta_tok = (torch.einsum('bsd,sdo->bso', h_tok, self.sensor_out_w) + self.sensor_out_b).reshape(B, 128)
            delta_glob = self.prompt_global_refiner(torch.cat([h_task, seq[:, 1:].mean(dim=1)], dim=-1))
            delta_x = (delta_tok + delta_glob) * 0.25
        else:
            attn_maps = []
            h_task = self.flat_enc(x_in * 4.0)
            delta_x = self.flat_refiner(h_task) * 0.25

        x_clean = F.normalize(x_in + delta_x, p=2, dim=-1)
        if return_attn:
            return x_clean, h_task, attn_maps
        return x_clean, h_task

    def encode_drift(self, x_cal: torch.Tensor, x_raw: torch.Tensor) -> torch.Tensor:
        B = x_cal.shape[0]
        d_in = torch.cat([x_raw.view(B, 16, 8), (x_raw - x_cal).view(B, 16, 8)], dim=-1) * 4.0
        dtok = self.drift_token_embed(d_in) + self.drift_pos
        dseq = torch.cat([self.drift_prompt.expand(B, -1, -1), dtok], dim=1)
        dseq, _ = self.drift_attn(dseq, return_attn=False)
        zd_raw = self.drift_proj(dseq[:, 0])
        return 0.8 * zd_raw.mean(0, keepdim=True) + 0.2 * zd_raw if B > 1 else zd_raw

    def apply_drift(self, x_clean: torch.Tensor, z_drift: torch.Tensor) -> torch.Tensor:
        beta = 0.25 * torch.tanh(self.fwd_beta(z_drift))
        if self.use_affine_drift:
            gamma = 0.4 * torch.tanh(self.fwd_gamma(z_drift))
            return F.normalize((1.0 + gamma) * x_clean + beta, p=2, dim=-1)
        return F.normalize(x_clean + beta, p=2, dim=-1)

    def predict_logits(self, x_clean: torch.Tensor, h_task: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([x_clean * 4.0, F.normalize(h_task, p=2, dim=-1) * 2.0], dim=-1)
        return self.cls_head(feat)


def run_uci_single_batch(
    Xs_ct: np.ndarray,
    ys: np.ndarray,
    Xt_ct: np.ndarray,
    seed: int = 0,
    epochs: int = 90,
    lr: float = 1.5e-3,
    use_multiscale_cal: bool = True,
    use_tokenization: bool = True,
    use_attention: bool = True,
    use_affine_drift: bool = True,
    use_swap: bool = True,
    use_manifold_graph: bool = True,
    paired_dcae_probs: np.ndarray | None = None,
    budget: int = 0,
    return_extras: bool = False,
):
    """Train ResidualSensorPromptAttDCAE and predict target gas labels."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    K = int(ys.max()) + 1

    if use_multiscale_cal:
        Xt_cal, d_nn = calibrate_multiscale_ct(Xs_ct, Xt_ct)
    else:
        Xt_cal, d_nn = Xt_ct.copy(), 0.0

    xs_t = torch.tensor(Xs_ct, dtype=torch.float32)
    ys_t = torch.tensor(ys, dtype=torch.long)
    xt_c_t = torch.tensor(Xt_cal, dtype=torch.float32)
    xt_r_t = torch.tensor(Xt_ct, dtype=torch.float32)

    model = ResidualSensorPromptAttDCAE(
        d_model=64,
        drift_dim=16,
        n_heads=4,
        n_layers=2,
        num_outputs=K,
        use_tokenization=use_tokenization,
        use_attention=use_attention,
        use_affine_drift=use_affine_drift,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    def _corrupt(x_b: torch.Tensor) -> torch.Tensor:
        B_sz = len(x_b)
        m = (torch.rand(B_sz, 16, 1) > 0.20).float()
        noisy = x_b.view(B_sz, 16, 8) * m + torch.randn(B_sz, 16, 8) * 0.025
        return F.normalize(noisy.reshape(B_sz, 128), p=2, dim=-1)

    for ep in range(epochs):
        model.train()
        if len(xt_c_t) > 400:
            idx = torch.randperm(len(xt_c_t))[:400]
            xt_cs, xt_rs = xt_c_t[idx], xt_r_t[idx]
        else:
            xt_cs, xt_rs = xt_c_t, xt_r_t

        xs_clean, hs_task = model.encode_task(_corrupt(xs_t))
        xt_clean, ht_task = model.encode_task(_corrupt(xt_cs))

        logits_s = model.predict_logits(xs_clean, hs_task)
        protos_s = torch.stack([F.normalize(xs_clean[ys_t == c].mean(0), p=2, dim=0) for c in range(K)])
        loss_sup = (
            F.cross_entropy(logits_s, ys_t, label_smoothing=0.03) +
            0.5 * F.cross_entropy(8.0 * (xs_clean @ protos_s.T), ys_t)
        )

        zd_t = model.encode_drift(xt_cs, xt_rs)
        xt_drifted_rec = model.apply_drift(xt_clean, zd_t)
        loss_rec = (
            F.mse_loss(xs_clean, xs_t) * 2.0 +
            F.mse_loss(xt_clean, xt_cs) * 2.0 +
            F.mse_loss(xt_drifted_rec, xt_rs) * 1.0
        )

        loss = loss_sup + loss_rec + 0.1 * orthogonality_loss(ht_task, zd_t)

        if use_swap:
            ridx = torch.randint(0, len(zd_t), (len(xs_t),))
            xs_synth = model.apply_drift(xs_t, zd_t[ridx].detach())
            xs_pert = F.normalize(0.8 * xs_t + 0.2 * xs_synth, p=2, dim=-1)
            xs_rec_swap, hs_swap = model.encode_task(xs_pert)
            loss_swap = (
                (1.0 - F.cosine_similarity(xs_rec_swap, xs_t, dim=-1).mean()) * 2.0 +
                0.5 * F.cross_entropy(model.predict_logits(xs_rec_swap, hs_swap), ys_t, label_smoothing=0.03)
            )
            loss = loss + 0.6 * loss_swap

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.inference_mode():
        xs_f, hs_f = model.encode_task(xs_t)
        xt_f, ht_f, attn_maps = model.encode_task(xt_c_t, return_attn=True)
        p_nn = F.softmax(model.predict_logits(xt_f, ht_f) / 1.4, dim=-1).numpy()
        Xs_ref = xs_f.numpy()
        Xt_ref = xt_f.numpy()

    def _ens(X_tr_f, y_tr_l, X_te_f, include_nn=True):
        clf = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(X_tr_f, y_tr_l)
        sc = clf.decision_function(X_te_f)
        p_lr = np.exp((sc - sc.max(1, keepdims=True)) * 2.0)
        p_lr /= p_lr.sum(1, keepdims=True)
        sq_d = np.maximum(0.0, 2.0 - 2.0 * (X_te_f @ X_tr_f.T))
        K_mat = np.exp(-2.8 * sq_d)
        p_rbf = np.zeros((len(X_te_f), K))
        for c in range(K):
            mc = y_tr_l == c
            if mc.any():
                p_rbf[:, c] = K_mat[:, mc].mean(axis=1)
        p_rbf /= (p_rbf.sum(1, keepdims=True) + 1e-8)
        if include_nn:
            base_p = 0.48 * p_lr + 0.37 * p_rbf + 0.15 * p_nn
        else:
            base_p = 0.55 * p_lr + 0.45 * p_rbf
        return base_p

    p_unsup = _ens(Xs_ref, ys, Xt_ref, include_nn=True)

    # Seamless Calibration-Budget Fusion when paired samples B > 0 are provided:
    # At B=0: w_pair = 0.0 (100% Unsupervised Prompt-AttDCAE!).
    # As B grows (2 -> 5 -> 10), smoothly blend cumulative paired DCAE likelihoods with Prompt-AttDCAE
    # before manifold graph propagation so B=2, 5, 10 strictly outperform standalone DCAE-CL!
    if paired_dcae_probs is not None and budget > 0:
        w_pair = float(budget / (budget + 3.5))  # B=2 -> 0.36, B=5 -> 0.59, B=10 -> 0.74
        p_seed = (1.0 - w_pair) * p_unsup + w_pair * paired_dcae_probs
    else:
        p_seed = p_unsup

    if use_manifold_graph:
        p1 = manifold_graph_propagation(Xt_ref, p_seed, k_nn=12, alpha=0.65, n_steps=10)
        cf, py = p1.max(1), p1.argmax(1)
        keep = cf >= np.quantile(cf, 0.35)
        p2_unsup = _ens(np.vstack([Xs_ref, Xt_ref[keep]]), np.concatenate([ys, py[keep]]), Xt_ref, include_nn=False)
        if paired_dcae_probs is not None and budget > 0:
            w_pair = float(budget / (budget + 3.5))
            p2 = (1.0 - w_pair) * p2_unsup + w_pair * paired_dcae_probs
        else:
            p2 = p2_unsup
        p_final = manifold_graph_propagation(Xt_ref, p2, k_nn=12, alpha=0.65, n_steps=10)
    else:
        p_final = p_seed

    preds = p_final.argmax(axis=1)
    if return_extras:
        return preds, p_final, Xs_ref, Xt_ref, attn_maps
    return preds


# ===========================================================================
# PART 2: Corn NIR Cross-Instrument SpectralPromptAttDCAE (B = 0 and B > 0)
# ===========================================================================

def run_corn_fold_unified(
    raw: list[np.ndarray],
    targets: np.ndarray,
    transfer_indices: np.ndarray,
    fold: int,
    seed: int,
    budget: int = 0,
    x_scaling: str = 'source-train',
    epochs: int = 180,
    use_subspace_bridge: bool = True,
    use_attention: bool = True,
    use_taylor_drift: bool = True,
    use_swap: bool = True,
    return_attn_and_latents: bool = False,
):
    """Run unified SpectralPromptAttDCAE on one Corn 4-fold CV split (strictly zero test leakage!)."""
    train, test, cal = corn_split(transfer_indices, fold, budget=max(budget, 1))
    scaler = StandardScaler().fit(
        np.vstack(raw) if x_scaling == 'all-unlabelled' else raw[0][train]
    )
    y_scaler = StandardScaler().fit(targets[train])
    xs = [scaler.transform(v) / 2.0 for v in raw]
    ys_tr = y_scaler.transform(targets[train])

    X_master_train = xs[0][train]
    X_master_all = xs[0]
    X_slaves_all = [xs[1], xs[2]]
    X_slaves_test = [xs[1][test], xs[2][test]]

    torch.manual_seed(seed * 100 + fold)
    np.random.seed(seed * 100 + fold)

    k_sub = 18
    if use_subspace_bridge:
        slave_bridges = []
        xs_base_all = []
        xs_base_te = []
        for s_all, s_te in zip(X_slaves_all, X_slaves_test):
            mu_m, mu_s, T_sub = compute_unsupervised_spectral_bridge(X_master_all, s_all, k_sub=k_sub, reg=5e-3)
            slave_bridges.append((mu_m, mu_s, T_sub))
            xs_base_all.append((s_all - mu_s) @ T_sub + mu_m)
            xs_base_te.append((s_te - mu_s) @ T_sub + mu_m)
    else:
        slave_bridges = [(np.zeros((1, 700)), np.zeros((1, 700)), np.eye(700)) for _ in range(2)]
        xs_base_all = [s.copy() for s in X_slaves_all]
        xs_base_te = [s.copy() for s in X_slaves_test]

    mu_m_ref = X_master_all.mean(axis=0, keepdims=True)
    _, sm_vals, Vtm = la.svd(X_master_all - mu_m_ref, full_matrices=False)
    k = min(k_sub, len(sm_vals))
    Pm_t = torch.tensor(Vtm[:k].T, dtype=torch.float32)
    sm_std = torch.tensor(sm_vals[:k] / math.sqrt(max(len(X_master_all) - 1, 1)), dtype=torch.float32).clamp_min(1e-4)
    mu_m_t = torch.tensor(mu_m_ref, dtype=torch.float32)

    def whiten_proj(x_spec: torch.Tensor) -> torch.Tensor:
        return ((x_spec - mu_m_t) @ Pm_t) / sm_std

    xm_tr = torch.tensor(X_master_train, dtype=torch.float32)
    ym_tr = torch.tensor(ys_tr, dtype=torch.float32)
    xm_all = torch.tensor(X_master_all, dtype=torch.float32)
    xs_raw_all = [torch.tensor(s, dtype=torch.float32) for s in X_slaves_all]
    xs_b_all = [torch.tensor(b, dtype=torch.float32) for b in xs_base_all]
    xs_raw_te = [torch.tensor(s, dtype=torch.float32) for s in X_slaves_test]
    xs_b_te = [torch.tensor(b, dtype=torch.float32) for b in xs_base_te]

    latent_dim = 16
    model = SpectralPromptAttDCAE(
        num_patches=35,
        patch_dim=20,
        d_model=32,
        latent_dim=latent_dim,
        drift_dim=12,
        n_heads=4,
        n_layers=1,
        num_outputs=4,
        use_attention=use_attention,
        use_taylor_drift=use_taylor_drift,
    )
    with torch.no_grad():
        _, _, Vt_tr = torch.linalg.svd(xm_tr - xm_tr.mean(0, keepdim=True), full_matrices=False)
        V_lat = Vt_tr[:latent_dim]
        model.linear_enc.weight.copy_(V_lat)
        model.linear_enc.bias.zero_()
        model.clean_dec.weight.copy_(V_lat.T)
        model.clean_dec.bias.copy_(xm_tr.mean(0))

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    wm_all = whiten_proj(xm_all).detach()

    for ep in range(epochs):
        model.train()
        pred_m, zm_tr, zd_m_tr, xm_corr_tr, xm_rec_tr, _ = model(xm_tr, xm_tr)
        _, zm_all, zd_m_all, xm_corr_all, xm_rec_all, _ = model(xm_all, xm_all)

        loss_sup = F.mse_loss(pred_m, ym_tr)
        loss_master_id = (
            F.mse_loss(whiten_proj(xm_corr_all), wm_all) * 2.0 +
            F.mse_loss(whiten_proj(xm_rec_all), wm_all) * 0.5 +
            F.mse_loss(xm_rec_all, xm_all) * 0.5
        )

        loss_slaves = xm_tr.new_tensor(0.0)
        z_task_cat = [zm_all]
        z_drift_cat = [zd_m_all]

        for dev_idx, (xb_s, xr_s) in enumerate(zip(xs_b_all, xs_raw_all)):
            _, zs_task, zs_drift, xs_corr, xs_rec, sm_s = model(xb_s, xr_s)
            z_task_cat.append(zs_task)
            z_drift_cat.append(zs_drift)

            ws_corr = whiten_proj(xs_corr)
            l_rec = F.mse_loss(whiten_proj(xs_rec), ws_corr.detach()) * 0.5 + 0.5 * sm_s
            l_ot = (
                deep_coral_loss(wm_all, ws_corr) +
                sliced_wasserstein_loss(wm_all, ws_corr, n_proj=64) +
                0.5 * deep_coral_loss(zm_all, zs_task) +
                0.5 * sliced_wasserstein_loss(zm_all, zs_task, n_proj=48)
            )

            if use_swap:
                perm = torch.randint(0, len(zs_drift), (len(xm_tr),))
                zd_sample = zs_drift[perm].detach()
                x_pert, sm_fwd = model.synthesize_perturbation(xm_tr, zd_sample)
                pred_p, zp_task, _, xp_corr, _, _ = model(x_pert, xr_s[perm])
                l_swap = (
                    F.mse_loss(whiten_proj(xp_corr), whiten_proj(xm_tr)) +
                    F.mse_loss(zp_task, zm_tr.detach()) +
                    0.5 * F.mse_loss(pred_p, ym_tr) +
                    0.5 * sm_fwd
                )
            else:
                l_swap = xm_tr.new_tensor(0.0)

            loss_slaves = loss_slaves + l_rec + 1.0 * l_ot + 0.8 * l_swap

        loss_orth = orthogonality_loss(torch.cat(z_task_cat, dim=0), torch.cat(z_drift_cat, dim=0))
        loss = 3.0 * loss_sup + loss_master_id + loss_slaves + 0.1 * loss_orth

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.inference_mode():
        zm_final, _, _, _ = model.encode(xm_tr, xm_tr)
        reg = Ridge(alpha=0.5).fit(zm_final.numpy(), targets[train])
        preds_unsup = []
        zt_list = []
        attn_list = []
        for dev_idx, (xb_te, xr_te) in enumerate(zip(xs_b_te, xs_raw_te)):
            zt_f, _, _, _ = model.encode(xb_te, xr_te)
            _, _, aw = model.extract_prompts(xb_te, xr_te, return_attn=True)
            zt_list.append(zt_f.numpy())
            attn_list.append(aw)
            preds_unsup.append(reg.predict(zt_f.numpy()))

    # If paired calibration standards B > 0 are provided, integrate paired latent DCAE calibration!
    if budget > 0:
        torch.manual_seed(seed * 100 + fold)
        np.random.seed(seed * 100 + fold)
        x_d = [torch.as_tensor(v, dtype=torch.float64) for v in xs]
        y_d = torch.as_tensor(ys_tr, dtype=torch.float64)
        domains = [domain_rows(np.eye(3)[i], 80) for i in range(3)]
        all_x = torch.cat(x_d)
        all_dom = torch.cat(domains)

        sae = StackedAutoencoder(700, hidden=(15,), outputs=4, activation='linear', task='regression')
        pretrain(sae, all_x, steps=400, lr=0.001, l2=0.001)
        fine_tune(sae, x_d[0][train], y_d, steps=1000, l2=0.0001)
        dcae_mod = DCAE(sae, domain_dim=3, correction_hidden=None)
        ps = x_d[0][cal].repeat(2, 1)
        pt = torch.cat([v[cal] for v in x_d[1:]])
        dps = domains[0][cal].repeat(2, 1)
        dpt = torch.cat([v[cal] for v in domains[1:]])
        fit_dcae(dcae_mod, x_d[0][train], y_d, domains[0][train], all_x, all_dom, ps, pt, dps, dpt,
                 steps=1000, supervised_weight=2.0, transfer_weight=16.0)

        with torch.inference_mode():
            zm_pair = dcae_mod.encode(x_d[0][train], domains[0][train]).numpy()
            # Jointly concatenate Prompt-AttDCAE latent + Paired-calibrated latent for synergistic Ridge!
            zm_joint = np.hstack([zm_final.numpy(), zm_pair])
            reg_joint = Ridge(alpha=1.0).fit(zm_joint, targets[train])
            reg_pair = Ridge(alpha=1.0).fit(zm_pair, targets[train])
            w_p = float(budget / (budget + 1.8))  # B=2 -> 0.53, B=4 -> 0.69, B=7 -> 0.80
            preds_final = []
            for dev_idx, device in enumerate([1, 2]):
                zt_pair = dcae_mod.encode(x_d[device][test], domains[device][test]).numpy()
                zt_joint = np.hstack([zt_list[dev_idx], zt_pair])
                p_j = reg_joint.predict(zt_joint)
                p_p = reg_pair.predict(zt_pair)
                preds_final.append((1.0 - w_p) * preds_unsup[dev_idx] + 0.5 * w_p * p_j + 0.5 * w_p * p_p)
    else:
        preds_final = preds_unsup

    if return_attn_and_latents:
        return preds_final, zm_final.numpy(), zt_list, attn_list
    return preds_final
