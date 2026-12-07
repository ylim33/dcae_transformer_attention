"""Test Residual Cross-Sensor Self-Attention Denoising & Drift-Swap Autoencoder (Zero-Init Residual)."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score

from uci_prompt_att_dcae import load_uci_clifford_tuma, build_calibrated_views
from prompt_att_dcae import CrossChannelSelfAttentionBlock, orthogonality_loss, manifold_graph_propagation

torch.set_num_threads(1)


class ResidualSensorPromptAttDCAE(nn.Module):
    """Zero-Initialized Residual 16-Sensor Self-Attention Autoencoder with [TASK] & [DRIFT] Prompts."""

    def __init__(self, d_model: int = 64, drift_dim: int = 16, n_heads: int = 4, n_layers: int = 2, num_outputs: int = 6):
        super().__init__()
        self.num_tokens = 16
        self.token_dim = 8
        self.d_model = d_model

        # [TASK] Sensor-Token Stream (strictly receives calibrated 16x8 sensor tokens!)
        self.sensor_embed = nn.Sequential(
            nn.Linear(8, d_model),
            nn.LayerNorm(d_model),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)
        self.task_prompt = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.task_blocks = nn.ModuleList([
            CrossChannelSelfAttentionBlock(d_model, n_heads=n_heads, mlp_ratio=2.0, dropout=0.1)
            for _ in range(n_layers)
        ])
        self.task_norm = nn.LayerNorm(d_model)

        # Token-wise zero-initialized residual denoiser/refiner: maps each sensor token back to R^8
        self.token_refiner = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 8),
        )
        nn.init.zeros_(self.token_refiner[-1].weight)
        nn.init.zeros_(self.token_refiner[-1].bias)

        # Separate [DRIFT] Prompt Stream (observes raw vs calibrated sensor discrepancy)
        self.drift_token_embed = nn.Sequential(
            nn.Linear(16, d_model),
            nn.LayerNorm(d_model),
        )
        self.drift_prompt = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.drift_attn = CrossChannelSelfAttentionBlock(d_model, n_heads=n_heads, mlp_ratio=2.0, dropout=0.1)
        self.drift_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, drift_dim),
            nn.Tanh(),
        )

        # Forward Affine Drift Generator: clean 128-D -> drifted target space
        self.fwd_gamma = nn.Linear(drift_dim, 128)
        self.fwd_beta = nn.Linear(drift_dim, 128)
        nn.init.zeros_(self.fwd_gamma.weight)
        nn.init.zeros_(self.fwd_gamma.bias)
        nn.init.zeros_(self.fwd_beta.weight)
        nn.init.zeros_(self.fwd_beta.bias)

        # Supervised cosine classifier head on refined 128-D + [TASK] prompt
        self.cls_head = nn.Linear(128 + d_model, num_outputs)

    def encode_task(self, x_in: torch.Tensor, return_attn: bool = False):
        B = x_in.shape[0]
        # Scale by 4.0 so each 8-dim sensor token has ~O(1) variance
        t_sens = x_in.view(B, 16, 8) * 4.0
        tok = self.sensor_embed(t_sens) + self.pos_embed
        seq = torch.cat([self.task_prompt.expand(B, -1, -1), tok], dim=1)  # (B, 17, d_model)

        attn_maps = []
        for blk in self.task_blocks:
            seq, aw = blk(seq, return_attn=return_attn)
            if return_attn and aw is not None:
                attn_maps.append(aw)

        seq = self.task_norm(seq)
        h_task = seq[:, 0]       # (B, d_model) global [TASK] summary prompt
        h_tok = seq[:, 1:]       # (B, 16, d_model) contextualized sensor tokens

        # Context-conditioned per-sensor residual correction
        h_cat = torch.cat([h_tok, h_task.unsqueeze(1).expand(-1, 16, -1)], dim=-1)
        delta_x = self.token_refiner(h_cat).reshape(B, 128) * 0.25
        x_clean = F.normalize(x_in + delta_x, p=2, dim=-1)

        if return_attn:
            return x_clean, h_task, attn_maps
        return x_clean, h_task

    def encode_drift(self, x_cal: torch.Tensor, x_raw: torch.Tensor) -> torch.Tensor:
        B = x_cal.shape[0]
        d_in = torch.cat([x_raw.view(B, 16, 8), (x_raw - x_cal).view(B, 16, 8)], dim=-1) * 4.0
        dtok = self.drift_token_embed(d_in) + self.pos_embed
        dseq = torch.cat([self.drift_prompt.expand(B, -1, -1), dtok], dim=1)
        dseq, _ = self.drift_attn(dseq, return_attn=False)
        zd_raw = self.drift_proj(dseq[:, 0])
        if B > 1:
            return 0.8 * zd_raw.mean(0, keepdim=True) + 0.2 * zd_raw
        return zd_raw

    def apply_drift(self, x_clean: torch.Tensor, z_drift: torch.Tensor) -> torch.Tensor:
        gamma = 0.4 * torch.tanh(self.fwd_gamma(z_drift))
        beta = 0.25 * torch.tanh(self.fwd_beta(z_drift))
        return F.normalize((1.0 + gamma) * x_clean + beta, p=2, dim=-1)

    def predict_logits(self, x_clean: torch.Tensor, h_task: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([x_clean * 4.0, F.normalize(h_task, p=2, dim=-1) * 2.0], dim=-1)
        return self.cls_head(feat)


def _worker(args):
    batch, Xs, ys, Xt, yt, seed = args
    torch.manual_seed(seed)
    np.random.seed(seed)
    K = 6
    Xt_cal, d_nn, _, _ = build_calibrated_views(Xs, Xt)

    xs_t = torch.tensor(Xs, dtype=torch.float32)
    ys_t = torch.tensor(ys, dtype=torch.long)
    xt_c_t = torch.tensor(Xt_cal, dtype=torch.float32)
    xt_r_t = torch.tensor(Xt, dtype=torch.float32)

    model = ResidualSensorPromptAttDCAE()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=90, eta_min=1e-4)

    for ep in range(90):
        model.train()
        if len(xt_c_t) > 400:
            idx = torch.randperm(len(xt_c_t))[:400]
            xt_cs, xt_rs = xt_c_t[idx], xt_r_t[idx]
        else:
            xt_cs, xt_rs = xt_c_t, xt_r_t

        # 1. Cross-Sensor Denoising on BOTH Source and Unlabeled Target (corrupt 3 random sensors + Gaussian noise)
        def _corrupt(x_b: torch.Tensor) -> torch.Tensor:
            B_sz = len(x_b)
            m = (torch.rand(B_sz, 16, 1) > 0.20).float()
            noisy = x_b.view(B_sz, 16, 8) * m + torch.randn(B_sz, 16, 8) * 0.025
            return F.normalize(noisy.reshape(B_sz, 128), p=2, dim=-1)

        xs_clean, hs_task = model.encode_task(_corrupt(xs_t))
        xt_clean, ht_task = model.encode_task(_corrupt(xt_cs))

        # Supervised class margin + Supervised Contrastive prototype pull on Source
        logits_s = model.predict_logits(xs_clean, hs_task)
        protos_s = torch.stack([F.normalize(xs_clean[ys_t == c].mean(0), p=2, dim=0) for c in range(K)])
        loss_sup = (
            F.cross_entropy(logits_s, ys_t, label_smoothing=0.03) +
            0.5 * F.cross_entropy(8.0 * (xs_clean @ protos_s.T), ys_t)
        )

        # Denoising Autoencoder Reconstruction (recover uncorrupted clean profile + drift profile!)
        zd_t = model.encode_drift(xt_cs, xt_rs)
        xt_drifted_rec = model.apply_drift(xt_clean, zd_t)
        loss_rec = (
            F.mse_loss(xs_clean, xs_t) * 2.0 +
            F.mse_loss(xt_clean, xt_cs) * 2.0 +
            F.mse_loss(xt_drifted_rec, xt_rs) * 1.0
        )

        # Cross-Domain Residual Drift-Swap Augmentation on Source
        ridx = torch.randint(0, len(zd_t), (len(xs_t),))
        xs_synth = model.apply_drift(xs_t, zd_t[ridx].detach())
        # Perturb calibrated source slightly toward residual target drift and require invariant recovery!
        xs_pert = F.normalize(0.8 * xs_t + 0.2 * xs_synth, p=2, dim=-1)
        xs_rec_swap, hs_swap = model.encode_task(xs_pert)
        loss_swap = (
            (1.0 - F.cosine_similarity(xs_rec_swap, xs_t, dim=-1).mean()) * 2.0 +
            0.5 * F.cross_entropy(model.predict_logits(xs_rec_swap, hs_swap), ys_t, label_smoothing=0.03)
        )

        loss_orth = orthogonality_loss(ht_task, zd_t)
        loss = loss_sup + loss_rec + 0.6 * loss_swap + 0.1 * loss_orth

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.inference_mode():
        xs_f, hs_f = model.encode_task(xs_t)
        xt_f, ht_f = model.encode_task(xt_c_t)
        p_nn = F.softmax(model.predict_logits(xt_f, ht_f), dim=-1).numpy()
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
            return 0.45 * p_lr + 0.35 * p_rbf + 0.20 * p_nn
        return 0.55 * p_lr + 0.45 * p_rbf

    p0 = _ens(Xs_ref, ys, Xt_ref, include_nn=True)
    p1 = manifold_graph_propagation(Xt_ref, p0, k_nn=12, alpha=0.65, n_steps=10)
    cf, py = p1.max(1), p1.argmax(1)
    keep = cf >= np.quantile(cf, 0.35)
    p2 = _ens(np.vstack([Xs_ref, Xt_ref[keep]]), np.concatenate([ys, py[keep]]), Xt_ref, include_nn=False)
    p_final = manifold_graph_propagation(Xt_ref, p2, k_nn=12, alpha=0.65, n_steps=10)
    return batch, float(accuracy_score(yt, p_final.argmax(1)))


if __name__ == '__main__':
    root = Path(__file__).resolve().parent.parent
    x_dir, y_list, _, _, _ = load_uci_clifford_tuma(root / 'data/UciData.mat', budget=0)
    tasks = [(b + 1, x_dir[0], y_list[0], x_dir[b], y_list[b], b) for b in range(1, 10)]
    with ProcessPoolExecutor(max_workers=9) as pool:
        res = list(pool.map(_worker, tasks))
    accs = [a for _, a in res]
    print("Residual-PromptAttDCAE B=0:", [round(a * 100, 2) for a in accs], f"Mean={np.mean(accs):.4%}")
