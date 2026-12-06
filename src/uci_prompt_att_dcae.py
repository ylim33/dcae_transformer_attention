"""Unified Clifford-Tuma Multi-Scale Prompt-AttDCAE for UCI E-Nose Drift Compensation.

Combines:
1. Clifford-Tuma Signed-Log Sensor Physics:
   Maps raw MOX sensor resistances R via sign(R)*log(1 + |R|), converting multiplicative
   sensor aging and power-law concentration scaling into structured additive/directional geometry.
2. Label-Shift-Invariant Manifold Drift Metric & Multi-Scale View Calibration:
   Measures true hardware drift via nearest-neighbor manifold distance D_NN(Xt -> Xs) (immune to
   missing target gas classes!) to blend Sample-Intrinsic, 8x8 Per-Sensor Block, and 128x128
   Array-Level calibrated views.
3. 16-Sensor Multi-Head Self-Attention Autoencoder with [TASK] & [DRIFT] Prompt Tokens:
   Learns cross-sensor selectivity attention maps (16x16), disentangles [TASK] identity from
   [DRIFT] aging state via orthogonality + affine decoder reconstruction + drift-swap synthesis,
   and refines target predictions via manifold k-NN graph propagation.
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import scipy.io as sio
import scipy.linalg as la
import torch
from torch import nn
from torch.nn import functional as F

from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

from prompt_att_dcae import (
    CrossChannelSelfAttentionBlock,
    orthogonality_loss,
    deep_coral_loss,
    manifold_graph_propagation,
)

torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Strict Leakage-Free Data Loader in Clifford-Tuma Log-Resistance Space
# ---------------------------------------------------------------------------

def load_uci_clifford_tuma(data_path: Path, budget: int = 10):
    """Load UciData.mat using Batch-1-only signed-log reference scaling and exact calibration masks."""
    from scipy.spatial.distance import cdist
    mat = sio.loadmat(data_path)
    raw = list(mat['data'][0])
    labels = [a.ravel().astype(np.int64) - 1 for a in mat['label'][0]]
    tsrc_raw = list(mat['Tsrc'][0])
    ttar_raw = list(mat['Ttar'][0])

    # Exact duplicate-aware calibration evaluation masks (identical to dcae/data.py!)
    masks = []
    for i, (s_r, t_r) in enumerate(zip(tsrc_raw, ttar_raw), 1):
        b_use = min(max(budget, 1), len(t_r))
        dists = cdist(t_r[:b_use], raw[i])
        mask = ~np.any(dists <= 1e-5, axis=0)
        masks.append(mask)

    # Fit signed-log z-score strictly on Source Batch 1 ONLY (zero target leakage!)
    rlog = [np.sign(a) * np.log1p(np.abs(a)) for a in raw]
    mu0 = rlog[0].mean(axis=0, keepdims=True)
    sd0 = rlog[0].std(axis=0, keepdims=True) + 1e-6

    def _norm_l2(arr_raw: np.ndarray) -> np.ndarray:
        z = (np.sign(arr_raw) * np.log1p(np.abs(arr_raw)) - mu0) / sd0
        return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-6)

    x_dir = [_norm_l2(a) for a in raw]
    if budget > 0:
        ps_dir = [_norm_l2(a[:budget]) for a in tsrc_raw]
        pt_dir = [_norm_l2(a[:budget]) for a in ttar_raw]
    else:
        ps_dir = [np.zeros((0, 128)) for _ in tsrc_raw]
        pt_dir = [np.zeros((0, 128)) for _ in ttar_raw]

    return x_dir, labels, ps_dir, pt_dir, masks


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


def build_calibrated_views(Xs: np.ndarray, Xt: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Compute label-shift-invariant manifold drift & multi-scale calibrated target views."""
    d_nn = float((1.0 - (Xt @ Xs.T).max(axis=1)).mean())
    w_align = float(np.clip((d_nn - 0.12) / 0.14, 0.0, 1.0))
    sh_g = float(np.clip(60.0 / max(len(Xt), 1), 0.02, 0.40))
    Xt_glob = _shrinkage_coral(Xs, Xt, shrink=sh_g)
    Xt_blk = _sensor_block_coral(Xs, Xt, shrink=0.08)
    Xt_cal = (1.0 - w_align) * Xt + w_align * (0.65 * Xt_glob + 0.35 * Xt_blk)
    Xt_cal /= (np.linalg.norm(Xt_cal, axis=1, keepdims=True) + 1e-6)
    return Xt_cal, d_nn, Xt_blk, Xt_glob


# ---------------------------------------------------------------------------
# 16-Sensor Prompt-AttDCAE Network
# ---------------------------------------------------------------------------

class SensorPromptAttDCAE(nn.Module):
    """16-Sensor Self-Attention Autoencoder with [TASK] & [DRIFT] Prompts and Affine Drift Decoder."""

    def __init__(
        self,
        num_tokens: int = 16,
        token_dim: int = 8,
        d_model: int = 64,
        latent_dim: int = 48,
        drift_dim: int = 16,
        n_heads: int = 4,
        n_layers: int = 2,
        num_outputs: int = 6,
        dropout: float = 0.1,
        use_tokenization: bool = True,
        use_attention: bool = True,
        use_affine_drift: bool = True,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.input_dim = num_tokens * token_dim
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.drift_dim = drift_dim
        self.num_outputs = num_outputs
        self.use_tokenization = use_tokenization
        self.use_attention = use_attention
        self.use_affine_drift = use_affine_drift

        if use_tokenization:
            # Each of the 16 sensor tokens receives: [calibrated_8d, raw_drift_diff_8d, cross_sensor_contrast_8d]
            self.token_embed = nn.Sequential(
                nn.Linear(token_dim * 3, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )
            self.pos_embed = nn.Parameter(torch.randn(1, num_tokens, d_model) * 0.02)
            self.task_prompt = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            self.drift_prompt = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

            if use_attention:
                self.blocks = nn.ModuleList([
                    CrossChannelSelfAttentionBlock(d_model, n_heads=n_heads, mlp_ratio=2.0, dropout=dropout)
                    for _ in range(n_layers)
                ])
            else:
                self.blocks = nn.ModuleList([
                    nn.Sequential(
                        nn.LayerNorm(d_model),
                        nn.Linear(d_model, d_model * 2),
                        nn.GELU(),
                        nn.Linear(d_model * 2, d_model),
                    )
                    for _ in range(n_layers)
                ])
            self.norm = nn.LayerNorm(d_model)
            self.task_proj = nn.Sequential(
                nn.Linear(d_model * 2, latent_dim),
                nn.LayerNorm(latent_dim),
            )
            self.drift_proj = nn.Sequential(
                nn.Linear(d_model, drift_dim),
                nn.Tanh(),
            )
        else:
            # Flat MLP Autoencoder ablation (no 16x8 sensor tokenization)
            self.flat_enc = nn.Sequential(
                nn.Linear(self.input_dim * 2, d_model * 2),
                nn.LayerNorm(d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.task_proj = nn.Sequential(
                nn.Linear(d_model, latent_dim),
                nn.LayerNorm(latent_dim),
            )
            self.drift_proj = nn.Sequential(
                nn.Linear(d_model, drift_dim),
                nn.Tanh(),
            )

        # Residual skip preserves calibrated directional geometry
        self.res_skip = nn.Linear(self.input_dim, latent_dim)

        # Canonical Master Decoder D_clean: z_task -> clean Batch-1 directional sensor profile
        self.clean_decoder = nn.Sequential(
            nn.Linear(latent_dim, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, self.input_dim),
        )
        # Affine Drift Operator driven by [DRIFT] prompt: models multiplicative & additive drift
        self.fwd_gamma = nn.Linear(drift_dim, self.input_dim)
        self.fwd_beta = nn.Linear(drift_dim, self.input_dim)
        nn.init.zeros_(self.fwd_gamma.weight)
        nn.init.zeros_(self.fwd_gamma.bias)
        nn.init.zeros_(self.fwd_beta.weight)
        nn.init.zeros_(self.fwd_beta.bias)

        self.head = nn.Linear(latent_dim, num_outputs)

    def encode(self, x_cal: torch.Tensor, x_raw: torch.Tensor, return_attn: bool = False):
        B = x_cal.shape[0]
        if self.use_tokenization:
            t_cal = x_cal.view(B, self.num_tokens, self.token_dim)
            t_diff = (x_raw - x_cal).view(B, self.num_tokens, self.token_dim)
            c_mean = t_cal.mean(dim=1, keepdim=True)
            c_std = t_cal.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
            t_con = (t_cal - c_mean) / c_std

            tok = self.token_embed(torch.cat([t_cal, t_diff, t_con], dim=-1)) + self.pos_embed
            seq = torch.cat([
                self.task_prompt.expand(B, -1, -1),
                self.drift_prompt.expand(B, -1, -1),
                tok,
            ], dim=1)

            attn_maps = []
            if self.use_attention:
                for blk in self.blocks:
                    seq, aw = blk(seq, return_attn=return_attn)
                    if return_attn and aw is not None:
                        attn_maps.append(aw)
            else:
                for blk in self.blocks:
                    seq = seq + blk(seq)

            seq = self.norm(seq)
            h_task = seq[:, 0]
            h_drift = seq[:, 1]
            h_sens = seq[:, 2:].mean(dim=1)
            z_att = self.task_proj(torch.cat([h_task, h_sens], dim=-1))
            z_drift_raw = self.drift_proj(h_drift)
        else:
            attn_maps = []
            h = self.flat_enc(torch.cat([x_cal, x_raw - x_cal], dim=-1))
            z_att = self.task_proj(h)
            z_drift_raw = self.drift_proj(h)

        z_task = F.normalize(0.45 * z_att + 0.55 * self.res_skip(x_cal), p=2, dim=-1)
        if B > 1:
            z_drift = 0.8 * z_drift_raw.mean(dim=0, keepdim=True) + 0.2 * z_drift_raw
        else:
            z_drift = z_drift_raw

        if return_attn:
            return z_task, z_drift, attn_maps
        return z_task, z_drift

    def decode(self, z_task: torch.Tensor, z_drift: torch.Tensor | None = None):
        x_clean = F.normalize(self.clean_decoder(z_task), p=2, dim=-1)
        if z_drift is None:
            return x_clean, x_clean, torch.zeros_like(x_clean), torch.zeros_like(x_clean)
        beta = self.fwd_beta(z_drift)
        if self.use_affine_drift:
            gamma = 0.5 * torch.tanh(self.fwd_gamma(z_drift))
            x_rec = F.normalize((1.0 + gamma) * x_clean + beta, p=2, dim=-1)
        else:
            gamma = torch.zeros_like(beta)
            x_rec = F.normalize(x_clean + beta, p=2, dim=-1)
        return x_rec, x_clean, gamma, beta

    def apply_drift(self, x_clean: torch.Tensor, z_drift: torch.Tensor) -> torch.Tensor:
        beta = self.fwd_beta(z_drift)
        if self.use_affine_drift:
            gamma = 0.5 * torch.tanh(self.fwd_gamma(z_drift))
            return F.normalize((1.0 + gamma) * x_clean + beta, p=2, dim=-1)
        return F.normalize(x_clean + beta, p=2, dim=-1)

    def forward(self, x_cal: torch.Tensor, x_raw: torch.Tensor):
        z_task, z_drift = self.encode(x_cal, x_raw)
        x_rec, x_clean, gamma, beta = self.decode(z_task, z_drift)
        logits = self.head(z_task * 5.0)
        return logits, x_rec, x_clean, z_task, z_drift, gamma, beta


# ---------------------------------------------------------------------------
# Training & Inference Pipeline for Single Target Batch (Supports B = 0 and B > 0)
# ---------------------------------------------------------------------------

def fit_predict_uci_batch(
    Xs: np.ndarray,
    ys: np.ndarray,
    Xt: np.ndarray,
    seed: int = 0,
    pair_src: np.ndarray | None = None,
    pair_tar: np.ndarray | None = None,
    epochs: int = 130,
    lr: float = 2e-3,
    use_multiscale_cal: bool = True,
    use_tokenization: bool = True,
    use_attention: bool = True,
    use_affine_drift: bool = True,
    use_swap: bool = True,
    use_manifold_graph: bool = True,
    return_model_and_features: bool = False,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    K = int(ys.max()) + 1
    if use_multiscale_cal:
        Xt_cal, d_nn, _, _ = build_calibrated_views(Xs, Xt)
    else:
        Xt_cal = Xt.copy()
        d_nn = 0.0

    # If calibration pairs (B > 0) are available, also refine Xt_cal -> Xs via regularized calibration residual!
    has_pairs = pair_src is not None and pair_tar is not None and len(pair_src) > 0
    if has_pairs:
        # Calibrate pair_tar through same unsupervised multiscale operator first!
        if use_multiscale_cal:
            w_al = float(np.clip((d_nn - 0.12) / 0.14, 0.0, 1.0))
            sh_g = float(np.clip(60.0 / max(len(Xt), 1), 0.02, 0.40))
            # Apply exact same linear maps learned on Xt to pair_tar
            ms, mt = Xs.mean(0, keepdims=True), Xt.mean(0, keepdims=True)
            Cs = (1 - sh_g) * np.cov(Xs, rowvar=False) + sh_g * (np.trace(np.cov(Xs, rowvar=False)) / 128) * np.eye(128)
            Ct = (1 - sh_g) * np.cov(Xt, rowvar=False) + sh_g * (np.trace(np.cov(Xt, rowvar=False)) / 128) * np.eye(128)
            es, Us = la.eigh(Cs)
            et, Ut = la.eigh(Ct)
            Tg = (Ut * (np.maximum(et, 1e-6) ** -0.5)) @ Ut.T @ ((Us * (np.maximum(es, 1e-6) ** 0.5)) @ Us.T)
            pt_g = (pair_tar - mt) @ Tg + ms
            pt_b = np.zeros_like(pair_tar)
            for s in range(16):
                sl = slice(s * 8, (s + 1) * 8)
                cs_b = 0.92 * np.cov(Xs[:, sl], rowvar=False) + 0.08 * (np.trace(np.cov(Xs[:, sl], rowvar=False)) / 8) * np.eye(8)
                ct_b = 0.92 * np.cov(Xt[:, sl], rowvar=False) + 0.08 * (np.trace(np.cov(Xt[:, sl], rowvar=False)) / 8) * np.eye(8)
                esb, Usb = la.eigh(cs_b)
                etb, Utb = la.eigh(ct_b)
                Tb = (Utb * (np.maximum(etb, 1e-6) ** -0.5)) @ Utb.T @ ((Usb * (np.maximum(esb, 1e-6) ** 0.5)) @ Usb.T)
                pt_b[:, sl] = (pair_tar[:, sl] - mt[:, sl]) @ Tb + ms[:, sl]
            pt_cal = (1.0 - w_al) * pair_tar + w_al * (0.65 * pt_g + 0.35 * pt_b)
            pt_cal /= (np.linalg.norm(pt_cal, axis=1, keepdims=True) + 1e-6)
        else:
            pt_cal = pair_tar.copy()

        # Low-rank / Ridge residual correction delta(x) from paired calibration samples!
        # Maps pt_cal -> pair_src with heavy L2 shrinkage toward identity so even B=2 never overfits!
        reg_lam = max(2.0, 20.0 / len(pair_src))
        A_p = pt_cal.T @ pt_cal + reg_lam * np.eye(128)
        B_p = pt_cal.T @ (pair_src - pt_cal)
        W_res = la.solve(A_p, B_p, assume_a='pos')
        bias_res = (pair_src - pt_cal - pt_cal @ W_res).mean(axis=0, keepdims=True) * min(1.0, len(pair_src) / 6.0)
        Xt_cal = Xt_cal + Xt_cal @ W_res + bias_res
        Xt_cal /= (np.linalg.norm(Xt_cal, axis=1, keepdims=True) + 1e-6)
        pt_cal = pt_cal + pt_cal @ W_res + bias_res
        pt_cal /= (np.linalg.norm(pt_cal, axis=1, keepdims=True) + 1e-6)

    xs_t = torch.tensor(Xs, dtype=torch.float32)
    ys_t = torch.tensor(ys, dtype=torch.long)
    xt_raw_t = torch.tensor(Xt, dtype=torch.float32)
    xt_cal_t = torch.tensor(Xt_cal, dtype=torch.float32)

    model = SensorPromptAttDCAE(
        num_tokens=16,
        token_dim=8,
        d_model=64,
        latent_dim=48,
        drift_dim=16,
        n_heads=4,
        n_layers=2,
        num_outputs=K,
        dropout=0.1,
        use_tokenization=use_tokenization,
        use_attention=use_attention,
        use_affine_drift=use_affine_drift,
    )

    # Initialize residual skip via top-48 SVD of Xs for crisp initial geometry
    with torch.no_grad():
        _, _, Vt = torch.linalg.svd(xs_t - xs_t.mean(0, keepdim=True), full_matrices=False)
        model.res_skip.weight.copy_(Vt[:48])
        model.res_skip.bias.zero_()

    if has_pairs:
        ps_t = torch.tensor(pair_src, dtype=torch.float32)
        pt_raw_t = torch.tensor(pair_tar, dtype=torch.float32)
        pt_cal_t = torch.tensor(pt_cal, dtype=torch.float32)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.1)
    warmup = int(epochs * 0.30)

    for ep in range(epochs):
        model.train()
        if len(xt_cal_t) > 450:
            t_idx = torch.randperm(len(xt_cal_t))[:450]
            xt_c_sub, xt_r_sub = xt_cal_t[t_idx], xt_raw_t[t_idx]
        else:
            xt_c_sub, xt_r_sub = xt_cal_t, xt_raw_t

        logits_s, rec_s, clean_s, zs_task, zs_drift, gamma_s, beta_s = model(xs_t, xs_t)
        logits_t, rec_t, clean_t, zt_task, zt_drift, gamma_t, beta_t = model(xt_c_sub, xt_r_sub)

        # 1. Supervised classification + prototype margin loss on Source
        protos_s = torch.stack([F.normalize(zs_task[ys_t == c].mean(0), p=2, dim=0) for c in range(K)])
        proto_logits_s = 5.0 * (zs_task @ protos_s.T)
        loss_sup = F.cross_entropy(logits_s, ys_t, label_smoothing=0.03) + 0.5 * F.cross_entropy(proto_logits_s, ys_t)

        # 2. Canonical Reconstruction + Drift Decoder Reconstruction
        loss_rec = (
            F.mse_loss(rec_s, xs_t) +
            F.mse_loss(rec_t, xt_r_sub) +
            F.mse_loss(clean_t, xt_c_sub) * 0.5 +
            (gamma_s.pow(2).mean() + beta_s.pow(2).mean()) * 2.0
        )

        # 3. Orthogonality Disentanglement
        loss_orth = orthogonality_loss(
            torch.cat([zs_task, zt_task], dim=0),
            torch.cat([zs_drift, zt_drift], dim=0),
        )

        loss = loss_sup + 1.0 * loss_rec + 0.1 * loss_orth

        # 4. Cross-Domain Drift-Swap Consistency (Synthesize target-drifted source samples!)
        if use_swap and ep >= warmup // 2:
            ridx = torch.randint(0, len(zt_drift), (len(xs_t),))
            zd_sample = zt_drift[ridx].detach()
            x_s2t_raw = model.apply_drift(xs_t, zd_sample)
            zs2t_task, zs2t_drift = model.encode(xs_t, x_s2t_raw)
            logits_s2t = model.head(zs2t_task * 5.0)
            loss_swap = (
                (1.0 - F.cosine_similarity(zs2t_task, zs_task.detach(), dim=-1).mean()) +
                0.5 * F.cross_entropy(logits_s2t, ys_t, label_smoothing=0.03) +
                0.25 * F.mse_loss(zs2t_drift, zd_sample)
            )
            ramp = min(1.0, (ep - warmup // 2) / max(1, warmup))
            loss = loss + 0.6 * ramp * loss_swap

        # 5. Unsupervised Entropy + Confident Prototype Refinement
        if ep >= warmup:
            ramp = min(1.0, (ep - warmup) / max(1, warmup))
            p_h = F.softmax(logits_t, dim=-1)
            p_p = F.softmax(5.0 * (zt_task @ protos_s.detach().T), dim=-1)
            probs = 0.5 * (p_h + p_p)
            cond_ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1).mean()
            loss = loss + 0.10 * ramp * cond_ent

            with torch.no_grad():
                agree = p_h.argmax(-1) == p_p.argmax(-1)
                conf, py = probs.detach().max(-1)
                valid = agree & (conf >= 0.72)
            if valid.sum() >= 8:
                loss_pl = (F.cross_entropy(logits_t[valid], py[valid], reduction='none') * conf[valid]).mean()
                loss = loss + 0.4 * ramp * loss_pl

        # 6. Optional Paired Calibration Loss (when budget > 0)
        if has_pairs:
            zp_s, _ = model.encode(ps_t, ps_t)
            zp_t, _ = model.encode(pt_cal_t, pt_raw_t)
            _, clean_pt, _, _ = model.decode(zp_t, None)
            loss_pair = (
                (1.0 - F.cosine_similarity(zp_s, zp_t, dim=-1).mean()) * 2.0 +
                F.mse_loss(clean_pt, ps_t)
            )
            loss = loss + 3.0 * loss_pair

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

    # Final Hybrid Attention-Manifold Inference (strictly unsupervised on Xt!)
    model.eval()
    with torch.inference_mode():
        zs_f, _ = model.encode(xs_t, xs_t)
        zt_f, _, attn_maps = model.encode(xt_cal_t, xt_raw_t, return_attn=True)
        p_nn_head = F.softmax(model.head(zt_f * 5.0), dim=-1).numpy()

        zs_np = zs_f.numpy()
        zt_np = zt_f.numpy()

    # Combine Attention latent space + calibrated directional space for maximum margin + curved concentration fidelity
    Z_src = np.hstack([zs_np, Xs]) / math.sqrt(2.0)
    Z_tar = np.hstack([zt_np, Xt_cal]) / math.sqrt(2.0)

    def _ensemble_probs(X_tr_feat, y_tr_lbl, X_te_feat):
        clf = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(X_tr_feat, y_tr_lbl)
        sc = clf.decision_function(X_te_feat)
        p_lr = np.exp((sc - sc.max(1, keepdims=True)) * 2.0)
        p_lr /= p_lr.sum(1, keepdims=True)

        sq_d = np.maximum(0.0, 2.0 - 2.0 * (X_te_feat @ X_tr_feat.T))
        K_mat = np.exp(-2.8 * sq_d)
        p_rbf = np.zeros((len(X_te_feat), K))
        for c in range(K):
            mask_c = y_tr_lbl == c
            if mask_c.any():
                p_rbf[:, c] = K_mat[:, mask_c].mean(axis=1)
        p_rbf /= (p_rbf.sum(1, keepdims=True) + 1e-8)
        return 0.45 * p_lr + 0.35 * p_rbf + 0.20 * p_nn_head

    p0 = _ensemble_probs(Z_src, ys, Z_tar)
    if use_manifold_graph:
        p1 = manifold_graph_propagation(Z_tar, p0, k_nn=12, alpha=0.65, n_steps=10)
        cf, py = p1.max(1), p1.argmax(1)
        keep = cf >= np.quantile(cf, 0.35)
        p2 = _ensemble_probs(np.vstack([Z_src, Z_tar[keep]]), np.concatenate([ys, py[keep]]), Z_tar)
        p_final = manifold_graph_propagation(Z_tar, p2, k_nn=12, alpha=0.65, n_steps=10)
    else:
        p_final = p0

    preds = p_final.argmax(axis=1)
    if return_model_and_features:
        return preds, model, zs_np, zt_np, attn_maps
    return preds
