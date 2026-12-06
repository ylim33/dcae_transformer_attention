"""CD-AttDCAE: Cross-Domain Attention Drift Correction Autoencoder for Unsupervised Drift Compensation.

Unified architecture supporting both:
- Electronic Nose Time-Varying Drift Classification (UCI 10-batch 36-month benchmark)
- NIR Cross-Instrument Calibration Transfer Regression (Corn 3-spectrometer benchmark)

Key Innovations (100% Pure Autoencoder + Transformer Cross-Domain Attention — ZERO Adversarial Discriminators):
1. Physics-Guided Zero-Parameter Pre-Alignment:
   - UCI E-Nose: Dual-View Sensor Representation combining amplitude-preserving arcsinh
     (drift-gated AdaBN + 8x8 per-sensor block alignment) and Clifford-Tuma signed-log directional rays
     gated by a parameter-free Source Leave-One-Out z-score Manifold Drift Gate.
   - Corn NIR: Whitened Principal Subspace Bridge (Orthogonal Procrustes + damped subspace
     whitening-coloring), validated under both transductive and strictly inductive target protocols.
2. Drift-Conditioned Denoising Autoencoder Backbone:
   - Explicitly separates source clean reconstruction D(h_s) from target drift-conditioned
     reconstruction D_t(h_t) = (1 + 0.4*tanh(gamma_t)) * D(h_t) + beta_t.
3. CSLS Hubness-Corrected Multi-Head Cross-Domain Memory Attention (Core Transformer Module):
   - Trains multi-head Query/Key spaces via LOO masked self-attention on source profiles & labels.
   - Corrects high-dimensional cross-domain hubness via CSLS similarity scaling without forcing
     absent classes (immune to label shift on Batches 3-5).
   - Couples Bidirectional S -> T -> S cycle consistency, Class-Conditional Latent Prototype Alignment
     (present classes only), and Adaptive-k_nn Sparse Target Self-Attention propagation.
4. Iterative Co-Calibrated Virtual-Standard Self-Calibration (Generalizing Ke Yan's Paired DCAE to B=0):
   - Discovers high-confidence class-filtered virtual transfer standards (x_t, x_bar_s, w_bal) via
     dual-view Cross-Domain Attention consensus with 5%-threshold gentle class balancing, solving a
     closed-form residual ridge drift operator directly generalizing physical paired calibration.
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

from data_utils import load_uci, load_corn, corn_split

torch.set_num_threads(1)


# ===========================================================================
# 1. Unified CSLS Hubness-Corrected Multi-Head Cross-Domain Memory Attention
# ===========================================================================

class CrossDomainMemoryAttention(nn.Module):
    """Multi-Head Cross-Domain Attention (Q=Target, K=Source Memory, V=Source Profiles/Labels)."""

    def __init__(
        self,
        d_in: int,
        n_heads: int = 4,
        d_head: int = 16,
        init_temp: float = 10.0,
        csls_k_w: float = 0.65,
    ):
        super().__init__()
        self.d_in = d_in
        self.n_heads = n_heads
        self.d_head = d_head
        self.csls_k_w = csls_k_w
        self.W_q = nn.Linear(d_in, n_heads * d_head, bias=False)
        self.W_k = nn.Linear(d_in, n_heads * d_head, bias=False)
        with torch.no_grad():
            w = F.normalize(torch.randn(n_heads * d_head, d_in), dim=-1)
            self.W_q.weight.copy_(w)
            self.W_k.weight.copy_(w)
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp)))

    def forward(
        self,
        h_q: torch.Tensor,
        h_k: torch.Tensor,
        v_mat: torch.Tensor,
        key_log_prior: torch.Tensor | None = None,
        mask_self: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        Nq, Nk = len(h_q), len(h_k)
        scale = self.log_temp.exp().clamp(2.0, 25.0)
        Q = F.normalize(self.W_q(h_q).view(Nq, self.n_heads, self.d_head), p=2, dim=-1)
        K = F.normalize(self.W_k(h_k).view(Nk, self.n_heads, self.d_head), p=2, dim=-1)
        sim = torch.einsum('qhd,khd->hqk', Q, K)  # (H, Nq, Nk)

        if self.csls_k_w > 0.0 and not mask_self and Nq >= 16 and Nk >= 16:
            with torch.no_grad():
                r_q = torch.topk(sim, k=min(15, Nk), dim=-1).values.mean(dim=-1, keepdim=True)
                r_k = torch.topk(sim, k=min(15, Nq), dim=-2).values.mean(dim=-2, keepdim=True)
            logits = scale * (sim - self.csls_k_w * r_k - 0.25 * r_q)
        else:
            logits = scale * sim

        if key_log_prior is not None:
            logits = logits + key_log_prior.view(1, 1, Nk)
        if mask_self and Nq == Nk:
            if Nq < 2:
                raise ValueError("LOO masked self-attention requires at least 2 samples (got Nq=1).")
            eye = torch.eye(Nq, dtype=torch.bool, device=h_q.device).unsqueeze(0)
            logits = logits.masked_fill(eye, -1e9)
        attn_avg = F.softmax(logits, dim=-1).mean(dim=0)  # (Nq, Nk)
        return attn_avg @ v_mat, attn_avg

    def sparse_target_self_attention(
        self, h_t: torch.Tensor, init_probs: torch.Tensor, k_nn: int | None = None, alpha: float = 0.70, steps: int = 12
    ) -> torch.Tensor:
        """Adaptive-k_nn Multi-Head Sparse Target Self-Attention refinement along concentration manifolds."""
        Nt = len(h_t)
        if Nt <= 4:
            return init_probs
        if k_nn is None:
            k_nn = int(np.clip(round(0.025 * Nt), 10, 45))
        Q = F.normalize(self.W_q(h_t).view(Nt, self.n_heads, self.d_head), p=2, dim=-1)
        K = F.normalize(self.W_k(h_t).view(Nt, self.n_heads, self.d_head), p=2, dim=-1)
        sim = torch.einsum('qhd,khd->hqk', Q, K).mean(dim=0)
        sim.fill_diagonal_(-1e9)
        k = min(k_nn, Nt - 1)
        top_v, top_i = torch.topk(sim, k=k, dim=-1)
        W = torch.zeros_like(sim)
        W.scatter_(1, top_i, F.softmax(top_v * 12.0, dim=-1))
        W = 0.5 * (W + W.T)
        deg_inv = 1.0 / W.sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        S = deg_inv * W * deg_inv.T
        P = init_probs
        for _ in range(steps):
            P = alpha * (S @ P) + (1.0 - alpha) * init_probs
            P = P / P.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return P


class CDAttDCAE_UCI(nn.Module):
    """Drift-Conditioned Denoising Autoencoder + CSLS Cross-Domain Memory Attention for E-Nose."""

    def __init__(
        self,
        d_in: int = 128,
        d_latent: int = 96,
        n_heads: int = 4,
        d_head: int | None = None,
        num_classes: int = 6,
        csls_k_w: float = 0.65,
    ):
        super().__init__()
        if d_head is None:
            d_head = max(d_latent // n_heads, 8)
        self.enc = nn.Sequential(
            nn.Linear(d_in, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(128, d_latent),
            nn.LayerNorm(d_latent),
        )
        self.dec = nn.Linear(d_latent, d_in)
        self.dec_gamma_t = nn.Parameter(torch.zeros(1, d_in))
        self.dec_beta_t = nn.Parameter(torch.zeros(1, d_in))
        self.cls_head = nn.Linear(d_latent, num_classes)
        self.cross_attn = CrossDomainMemoryAttention(
            d_latent, n_heads=n_heads, d_head=d_head, init_temp=10.0, csls_k_w=csls_k_w
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.enc(x), p=2, dim=-1)

    def decode(self, h: torch.Tensor, is_target: bool = False) -> torch.Tensor:
        out = self.dec(h)
        if is_target:
            out = (1.0 + 0.4 * torch.tanh(self.dec_gamma_t)) * out + self.dec_beta_t
        return out


# ===========================================================================
# 2. Physics-Guided Pre-Alignment & Virtual-Standard Calibration Operators
# ===========================================================================

def _shrinkage_coral(Xs: np.ndarray, Xt: np.ndarray, shrink: float) -> np.ndarray:
    ms = Xs.mean(axis=0, keepdims=True)
    mt = Xt.mean(axis=0, keepdims=True)
    Xs_c, Xt_c = Xs - ms, Xt - mt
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


def _sensor_block_coral(Xs: np.ndarray, Xt: np.ndarray, shrink: float, n_sensors: int = 16, d_per_sensor: int = 8) -> np.ndarray:
    d = Xs.shape[1]
    if n_sensors * d_per_sensor != d:
        return _shrinkage_coral(Xs, Xt, shrink=shrink)
    Xt_out = np.zeros_like(Xt)
    for s in range(n_sensors):
        sl = slice(s * d_per_sensor, (s + 1) * d_per_sensor)
        Xt_out[:, sl] = _shrinkage_coral(Xs[:, sl], Xt[:, sl], shrink=shrink)
    return Xt_out


def calibrate_source_zscore_gate(
    Xs: np.ndarray, Xt: np.ndarray, n_sensors: int = 16, d_per_sensor: int = 8
) -> tuple[np.ndarray, float, float]:
    """Parameter-free Source LOO 2.5-sigma Statistical Drift Gate + Multi-Scale Shrinkage CORAL."""
    sim_ss = Xs @ Xs.T
    np.fill_diagonal(sim_ss, -1.0)
    d_src_loo = 1.0 - sim_ss.max(axis=1)
    d0 = float(d_src_loo.mean())
    s0 = float(d_src_loo.std() + 1e-6)

    d_tar = float((1.0 - (Xt @ Xs.T).max(axis=1)).mean())
    z_drift = (d_tar - d0) / s0
    w_align = float(np.clip((z_drift - 2.5) / 3.0, 0.0, 1.0))

    sh_g = float(np.clip(64.0 / (64.0 + len(Xt)), 0.02, 0.40))
    sh_b = float(np.clip(8.0 / (8.0 + len(Xt)), 0.04, 0.25))
    Xt_glob = _shrinkage_coral(Xs, Xt, shrink=sh_g)
    Xt_blk = _sensor_block_coral(Xs, Xt, shrink=sh_b, n_sensors=n_sensors, d_per_sensor=d_per_sensor)
    Xt_cal = (1.0 - w_align) * Xt + w_align * (0.65 * Xt_glob + 0.35 * Xt_blk)
    Xt_cal /= (np.linalg.norm(Xt_cal, axis=1, keepdims=True) + 1e-6)
    return Xt_cal, z_drift, w_align


def prep_uci_dual_views(
    raw_s: np.ndarray, raw_t: np.ndarray, use_zgate: bool = True, n_sensors: int = 16, d_per_sensor: int = 8
):
    """Leakage-free Dual-View E-Nose Representation (Amplitude arcsinh + Directional Clifford-Tuma Ray)."""
    # View A: Amplitude-preserving arcsinh
    a, b = np.arcsinh(raw_s), np.arcsinh(raw_t)
    mu_a, sd_a = a.mean(0, keepdims=True), a.std(0, keepdims=True) + 1e-6
    xs_a = np.clip((a - mu_a) / sd_a, -10.0, 10.0)
    xt_a_src = np.clip((b - mu_a) / sd_a, -10.0, 10.0)
    xt_a_adabn = np.clip((b - b.mean(0, keepdims=True)) / (b.std(0, keepdims=True) + 1e-6), -10.0, 10.0)
    sh_b = float(np.clip(8.0 / (8.0 + len(raw_t)), 0.04, 0.25))
    xt_a_blk = np.clip(_sensor_block_coral(xs_a, xt_a_adabn, shrink=sh_b, n_sensors=n_sensors, d_per_sensor=d_per_sensor), -10.0, 10.0)

    # View B: Directional Clifford-Tuma signed-log unit ray
    ls = np.sign(raw_s) * np.log1p(np.abs(raw_s))
    lt = np.sign(raw_t) * np.log1p(np.abs(raw_t))
    mu_l, sd_l = ls.mean(0, keepdims=True), ls.std(0, keepdims=True) + 1e-6
    zs, zt = (ls - mu_l) / sd_l, (lt - mu_l) / sd_l
    xs_r = zs / (np.linalg.norm(zs, axis=1, keepdims=True) + 1e-6)
    xt_r = zt / (np.linalg.norm(zt, axis=1, keepdims=True) + 1e-6)

    if use_zgate:
        xt_r_init, z_drift, w_align = calibrate_source_zscore_gate(xs_r, xt_r, n_sensors=n_sensors, d_per_sensor=d_per_sensor)
        w_a = float(np.clip((z_drift - 1.5) / 2.5, 0.25, 1.0))
        xt_a_init = (1.0 - w_a) * xt_a_src + w_a * (0.5 * xt_a_adabn + 0.5 * xt_a_blk)
    else:
        z_drift, w_align = 0.0, 0.0
        xt_a_init = xt_a_src.copy()
        xt_r_init = xt_r.copy()

    return (
        xs_a.astype(np.float32),
        xt_a_init.astype(np.float32),
        xs_r.astype(np.float32),
        xt_r_init.astype(np.float32),
        z_drift,
        w_align,
    )


def safe_gentle_class_balance(w_co: np.ndarray, p_joint: np.ndarray, power: float = 0.30) -> np.ndarray:
    """Gentle class balancing across PRESENT predicted classes (>5% mass threshold prevents noise amplification)."""
    pred = p_joint.argmax(axis=1)
    K = p_joint.shape[1]
    total = float(w_co.sum())
    if total < 1e-6:
        return w_co
    w_bal = w_co.copy()
    for c in range(K):
        mask = (pred == c)
        frac = float(w_co[mask].sum()) / total
        if frac > 0.05:
            w_bal[mask] = w_co[mask] / (frac ** power)
    return w_bal


def solve_virtual_pair_drift_map(
    Xt_ref: np.ndarray,
    X_twin: np.ndarray,
    weights: np.ndarray,
    lam: float = 0.5,
    renorm: bool = False,
) -> np.ndarray:
    """Closed-form Attention-Weighted Virtual-Pair Drift Operator (Label-Shift-Free Unsupervised DCAE/DS)."""
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(w.sum())
    if w_sum < 1e-6:
        return Xt_ref.copy()
    wn = w / w_sum

    Xt64 = Xt_ref.astype(np.float64)
    Xs64 = X_twin.astype(np.float64)
    mu_t = (wn[:, None] * Xt64).sum(axis=0, keepdims=True)
    mu_s = (wn[:, None] * Xs64).sum(axis=0, keepdims=True)

    Xt_c = Xt64 - mu_t
    Xs_c = Xs64 - mu_s
    d = Xt64.shape[1]

    C_tt = (Xt_c.T * wn) @ Xt_c
    C_ts = (Xt_c.T * wn) @ Xs_c
    reg = lam * max(float(np.trace(C_tt)) / d, 1e-6)
    W = la.solve(C_tt + reg * np.eye(d), C_ts + reg * np.eye(d), assume_a='pos')

    Xt_corr = (Xt64 - mu_t) @ W + mu_s
    if renorm:
        Xt_corr = Xt_corr / (np.linalg.norm(Xt_corr, axis=1, keepdims=True) + 1e-6)
    else:
        Xt_corr = np.clip(Xt_corr, -10.0, 10.0)
    return Xt_corr.astype(np.float32)


def build_class_filtered_twin(attn_t2s: np.ndarray, xs: np.ndarray, ys: np.ndarray, p_joint: np.ndarray) -> np.ndarray:
    """Class-filtered sample-level virtual source twin: A_tilde(i,j) = norm(A(i,j) * p_joint(i, y_j))."""
    filt = attn_t2s * np.clip(p_joint[:, ys], 1e-6, 1.0)
    filt = filt / np.maximum(filt.sum(axis=1, keepdims=True), 1e-8)
    return (filt @ xs).astype(np.float32)


def compute_corn_subspace_bridge(Xm: np.ndarray, Xs: np.ndarray, k_sub: int = 18, reg: float = 5e-3):
    """Unsupervised Whitened Principal Subspace Bridge (Orthogonal Procrustes + Damped CORAL)."""
    mu_m = Xm.mean(axis=0, keepdims=True)
    mu_s = Xs.mean(axis=0, keepdims=True)
    Xm_c, Xs_c = Xm - mu_m, Xs - mu_s
    _, sm, Vtm = la.svd(Xm_c, full_matrices=False)
    _, ss, Vts = la.svd(Xs_c, full_matrices=False)
    k = min(k_sub, len(sm), len(ss))
    Pm, Ps = Vtm[:k].T, Vts[:k].T
    U_r, _, Vt_r = la.svd(Ps.T @ Pm, full_matrices=False)
    R_orth = U_r @ Vt_r
    Zm = Xm_c @ Pm
    Zs = (Xs_c @ Ps) @ R_orth
    Cm = (Zm.T @ Zm) / max(len(Zm) - 1, 1) + reg * np.eye(k)
    Cs = (Zs.T @ Zs) / max(len(Zs) - 1, 1) + reg * np.eye(k)
    em, Um = la.eigh(Cm)
    es, Us = la.eigh(Cs)
    Cs_inv_sqrt = (Us * (np.maximum(es, 1e-6) ** -0.5)) @ Us.T
    Cm_sqrt = (Um * (np.maximum(em, 1e-6) ** 0.5)) @ Um.T
    W_align = 0.45 * np.eye(k) + 0.55 * (Cs_inv_sqrt @ Cm_sqrt)
    T_sub = Ps @ R_orth @ W_align @ Pm.T
    return mu_m, mu_s, T_sub


# ===========================================================================
# 3. Leakage-Free UCI Loader & Unified Trainers
# ===========================================================================

def load_uci_ct(data_path: Path, budget: int = 10):
    mat = sio.loadmat(data_path)
    raw = list(mat['data'][0])
    labels = [a.ravel().astype(np.int64) - 1 for a in mat['label'][0]]
    tsrc_raw, ttar_raw = list(mat['Tsrc'][0]), list(mat['Ttar'][0])

    masks = []
    for i, t_r in enumerate(ttar_raw, 1):
        b_use = min(max(budget, 1), len(t_r))
        dists = cdist(t_r[:b_use], raw[i])
        masks.append(~np.any(dists <= 1e-5, axis=0))

    rlog = [np.sign(a) * np.log1p(np.abs(a)) for a in raw]
    mu0 = rlog[0].mean(axis=0, keepdims=True)
    sd0 = rlog[0].std(axis=0, keepdims=True) + 1e-6

    def _to_ray(arr):
        z = (np.sign(arr) * np.log1p(np.abs(arr)) - mu0) / sd0
        return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-6)

    x_ct = [_to_ray(a) for a in raw]
    x_std, _, _, _, _, _ = load_uci(data_path, budget=max(budget, 1))
    return x_ct, labels, masks, raw, x_std


def _fixed_cosine_kernel(
    h_q: torch.Tensor,
    h_k: torch.Tensor,
    v_mat: torch.Tensor,
    key_log_prior: torch.Tensor | None = None,
    mask_self: bool = False,
    csls_k_w: float = 0.0,
    temp: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-attention fixed-scale cosine kernel supporting LOO masking & CSLS for zero-confounder 2x2 ablation."""
    Nq, Nk = len(h_q), len(h_k)
    sim = h_q @ h_k.T
    if csls_k_w > 0.0 and not mask_self and Nq >= 16 and Nk >= 16:
        with torch.no_grad():
            r_q = torch.topk(sim, k=min(15, Nk), dim=-1).values.mean(dim=-1, keepdim=True)
            r_k = torch.topk(sim, k=min(15, Nq), dim=-2).values.mean(dim=-2, keepdim=True)
        logits = temp * (sim - csls_k_w * r_k - 0.25 * r_q)
    else:
        logits = temp * sim
    if key_log_prior is not None:
        logits = logits + key_log_prior.view(1, -1)
    if mask_self and Nq == Nk:
        if Nq < 2:
            raise ValueError("LOO masked kernel requires at least 2 samples.")
        eye = torch.eye(Nq, dtype=torch.bool, device=h_q.device)
        logits = logits.masked_fill(eye, -1e9)
    attn = F.softmax(logits, dim=-1)
    return attn @ v_mat, attn


def _fixed_sparse_graph_prop(h_t: torch.Tensor, init_probs: torch.Tensor, alpha: float = 0.70, steps: int = 12) -> torch.Tensor:
    """Non-attention fixed-cosine kNN graph propagation used ONLY for strictly fair isolated Attention ablation."""
    Nt = len(h_t)
    if Nt <= 4:
        return init_probs
    k_nn = int(np.clip(round(0.025 * Nt), 10, 45))
    sim = h_t @ h_t.T
    sim.fill_diagonal_(-1e9)
    k = min(k_nn, Nt - 1)
    top_v, top_i = torch.topk(sim, k=k, dim=-1)
    W = torch.zeros_like(sim)
    W.scatter_(1, top_i, F.softmax(top_v * 12.0, dim=-1))
    W = 0.5 * (W + W.T)
    deg_inv = 1.0 / W.sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    S = deg_inv * W * deg_inv.T
    P = init_probs
    for _ in range(steps):
        P = alpha * (S @ P) + (1.0 - alpha) * init_probs
        P = P / P.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return P


def _fit_uci_single_view_round(
    Xs: np.ndarray,
    ys: np.ndarray,
    Xt_in: np.ndarray,
    seed: int,
    n_heads: int = 4,
    epochs: int = 75,
    is_ray: bool = False,
    use_cross_attn: bool = True,
    use_learned_attn: bool = True,
    use_csls: bool = True,
    use_proto: bool = True,
    use_target_self_attn: bool = True,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    K_cls = int(ys.max()) + 1
    xs_t = torch.tensor(Xs, dtype=torch.float32)
    ys_t = torch.tensor(ys, dtype=torch.long)
    ys_oh = F.one_hot(ys_t, num_classes=K_cls).float()
    xt_t = torch.tensor(Xt_in, dtype=torch.float32)

    counts = torch.bincount(ys_t, minlength=K_cls).float().clamp_min(1.0)
    inv_f = (1.0 / counts)[ys_t]
    key_log_prior = torch.log(inv_f / inv_f.mean())

    noise_std = 0.025 if is_ray else 0.08
    d_lat = 64 if is_ray else 96
    csls_k_w = 0.65 if use_csls else 0.0

    model = CDAttDCAE_UCI(
        d_in=Xs.shape[1], d_latent=d_lat, n_heads=n_heads, num_classes=K_cls, csls_k_w=csls_k_w
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

    for ep in range(epochs):
        model.train()
        idx_t = torch.randperm(len(xt_t))[:500] if len(xt_t) > 500 else torch.arange(len(xt_t))
        xt_sub = xt_t[idx_t]
        xs_n = xs_t + noise_std * torch.randn_like(xs_t)
        xt_n = xt_sub + noise_std * torch.randn_like(xt_sub)
        if is_ray:
            xs_n = F.normalize(xs_n, dim=-1)
            xt_n = F.normalize(xt_n, dim=-1)

        hs = model.encode(xs_n)
        hs_clean = model.encode(xs_t)
        ht = model.encode(xt_n)

        loss_sup = F.cross_entropy(model.cls_head(hs * 6.0), ys_t, label_smoothing=0.03)
        rs = model.decode(hs, is_target=False)
        rt = model.decode(ht, is_target=True)
        if is_ray:
            loss_rec = 2.0 * (F.mse_loss(F.normalize(rs, dim=-1), xs_t) + F.mse_loss(F.normalize(rt, dim=-1), xt_sub))
        else:
            loss_rec = 1.0 * (F.smooth_l1_loss(rs, xs_t) + F.smooth_l1_loss(rt, xt_sub))
        loss = loss_sup + loss_rec

        if use_cross_attn:
            if use_learned_attn:
                p_loo, attn_loo = model.cross_attn(hs, hs_clean, ys_oh, key_log_prior=key_log_prior, mask_self=True)
            else:
                p_loo, attn_loo = _fixed_cosine_kernel(hs, hs_clean, ys_oh, key_log_prior=key_log_prior, mask_self=True)
            x_loo = attn_loo @ xs_t
            rec_loo = 2.0 * F.mse_loss(F.normalize(x_loo, dim=-1), xs_t) if is_ray else 0.5 * F.smooth_l1_loss(x_loo, xs_t)
            loss = loss + 0.8 * (F.nll_loss(p_loo.clamp_min(1e-8).log(), ys_t) + rec_loo)

            if ep >= 18:
                ramp = min(1.0, (ep - 18) / 28.0)
                if use_learned_attn:
                    p_t2s, attn_t2s = model.cross_attn(ht, hs_clean.detach(), ys_oh, key_log_prior=key_log_prior, mask_self=False)
                else:
                    p_t2s, attn_t2s = _fixed_cosine_kernel(
                        ht, hs_clean.detach(), ys_oh, key_log_prior=key_log_prior, mask_self=False, csls_k_w=csls_k_w
                    )
                h_bar = F.normalize(attn_t2s @ hs_clean.detach(), p=2, dim=-1)
                ent = -(p_t2s * p_t2s.clamp_min(1e-8).log()).sum(dim=-1)
                cert = (1.0 - ent / math.log(K_cls)).clamp(0.0, 1.0).detach()

                with torch.no_grad():
                    p_head_t = F.softmax(model.cls_head(ht * 6.0), dim=-1)
                    agree = (p_t2s.argmax(-1) == p_head_t.argmax(-1)).float()
                    w_al = (cert ** 2) * agree

                if w_al.sum() > 2.0:
                    cos_pull = ((1.0 - F.cosine_similarity(ht, h_bar.detach(), dim=-1)) * w_al).sum() / w_al.sum()
                    if use_learned_attn:
                        _, attn_s2t = model.cross_attn(hs_clean.detach(), ht, ht, mask_self=False)
                    else:
                        _, attn_s2t = _fixed_cosine_kernel(hs_clean.detach(), ht, ht, mask_self=False, csls_k_w=csls_k_w)
                    p_cycle = (attn_s2t @ p_t2s).clamp_min(1e-8)
                    loss_cycle = F.nll_loss(p_cycle.log(), ys_t)
                    loss = loss + ramp * (0.9 * cos_pull + 0.35 * loss_cycle)

                if use_target_self_attn and len(xt_sub) > 12:
                    with torch.no_grad():
                        xt_u = F.normalize(xt_sub, dim=-1)
                        sim_in = xt_u @ xt_u.T
                        sim_in.fill_diagonal_(-1e9)
                        _, top_i = torch.topk(sim_in, k=min(8, len(xt_sub) - 1), dim=-1)
                    p_nb = p_t2s[top_i].mean(dim=1).detach()
                    loss = loss + ramp * 0.35 * F.kl_div(p_t2s.clamp_min(1e-8).log(), p_nb, reduction='batchmean')

                if use_proto:
                    proto_loss = 0.0
                    n_active = 0
                    w_mat = p_t2s.detach() * (cert ** 2).unsqueeze(-1)
                    for c in range(K_cls):
                        mass_c = w_mat[:, c].sum()
                        if mass_c > 3.0:
                            mu_s_c = F.normalize(hs_clean[ys_t == c].mean(dim=0, keepdim=True), dim=-1).detach()
                            mu_t_c = F.normalize((w_mat[:, c:c + 1] * ht).sum(dim=0, keepdim=True) / mass_c, dim=-1)
                            proto_loss = proto_loss + (1.0 - F.cosine_similarity(mu_t_c, mu_s_c, dim=-1).squeeze())
                            n_active += 1
                    if n_active > 0:
                        loss = loss + ramp * 0.50 * (proto_loss / n_active)

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.inference_mode():
        hs_f = model.encode(xs_t)
        ht_f = model.encode(xt_t)
        p_mlp = F.softmax(model.cls_head(ht_f * 6.0), dim=-1)
        clf = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(hs_f.numpy(), ys)
        p_lr = F.softmax(torch.tensor(clf.decision_function(ht_f.numpy()), dtype=torch.float32) * 2.0, dim=-1)

        if use_cross_attn:
            if use_learned_attn:
                p_catt, attn_t2s_f = model.cross_attn(ht_f, hs_f, ys_oh, key_log_prior=key_log_prior, mask_self=False)
            else:
                p_catt, attn_t2s_f = _fixed_cosine_kernel(
                    ht_f, hs_f, ys_oh, key_log_prior=key_log_prior, mask_self=False, csls_k_w=csls_k_w
                )
            p0 = 0.30 * p_lr + 0.25 * p_mlp + 0.45 * p_catt
            if use_target_self_attn:
                if use_learned_attn:
                    p_fin = model.cross_attn.sparse_target_self_attention(ht_f, p0, k_nn=None, alpha=0.70, steps=12)
                else:
                    p_fin = _fixed_sparse_graph_prop(ht_f, p0, alpha=0.70, steps=12)
            else:
                p_fin = p0
            attn_np = attn_t2s_f.numpy()
        else:
            p_fin = 0.50 * p_lr + 0.50 * p_mlp
            attn_np = None

    return p_fin.numpy(), attn_np, hs_f.numpy(), ht_f.numpy()


def train_eval_uci_cd_att_dcae(
    raw_s: np.ndarray,
    ys: np.ndarray,
    raw_t: np.ndarray,
    seed: int = 0,
    n_heads: int = 4,
    epochs: int = 75,
    n_rounds: int = 3,
    use_zgate: bool = True,
    use_cross_attn: bool = True,
    use_learned_attn: bool = True,
    use_csls: bool = True,
    use_proto: bool = True,
    use_target_self_attn: bool = True,
    use_gentle_bal: bool = True,
    view_mode: str = 'dual',
    n_sensors: int = 16,
    d_per_sensor: int = 8,
    return_extras: bool = False,
):
    """Train & evaluate Dual-View Virtual-Standard Self-Calibrating CD-AttDCAE on E-Nose (B=0)."""
    raw_s = np.asarray(raw_s, dtype=np.float64)
    raw_t = np.asarray(raw_t, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.int64).ravel()
    if raw_s.ndim != 2 or raw_t.ndim != 2 or raw_s.shape[1] != raw_t.shape[1]:
        raise ValueError(f"Mismatched feature dimensions: raw_s={raw_s.shape}, raw_t={raw_t.shape}")
    if len(raw_s) != len(ys) or len(raw_s) < 2 or len(raw_t) < 2:
        raise ValueError(f"Invalid sample counts: Ns={len(raw_s)}, len(ys)={len(ys)}, Nt={len(raw_t)}")
    if not (np.all(np.isfinite(raw_s)) and np.all(np.isfinite(raw_t))):
        raise ValueError("Input features contain NaN or Inf.")
    K_cls = int(ys.max()) + 1
    if len(np.unique(ys)) < 2:
        raise ValueError("Source labels must contain at least 2 distinct classes.")
    xs_a, xt_a_init, xs_r, xt_r_init, z_drift, w_align = prep_uci_dual_views(
        raw_s, raw_t, use_zgate=use_zgate, n_sensors=n_sensors, d_per_sensor=d_per_sensor
    )

    if not use_cross_attn:
        n_rounds = 1

    xt_a_curr = xt_a_init.copy()
    xt_r_curr = xt_r_init.copy()
    p_joint = None
    hs_out, ht_out, attn_out = None, None, None

    for r in range(n_rounds):
        if view_mode in ('dual', 'amplitude'):
            pa, attn_a, hs_a, ht_a = _fit_uci_single_view_round(
                xs_a, ys, xt_a_curr, seed=seed + r * 17, n_heads=n_heads, epochs=epochs,
                is_ray=False, use_cross_attn=use_cross_attn, use_learned_attn=use_learned_attn,
                use_csls=use_csls, use_proto=use_proto, use_target_self_attn=use_target_self_attn,
            )
        if view_mode in ('dual', 'ray'):
            pr, attn_r, hs_r, ht_r = _fit_uci_single_view_round(
                xs_r, ys, xt_r_curr, seed=seed + r * 17 + 5, n_heads=n_heads, epochs=epochs,
                is_ray=True, use_cross_attn=use_cross_attn, use_learned_attn=use_learned_attn,
                use_csls=use_csls, use_proto=use_proto, use_target_self_attn=use_target_self_attn,
            )

        if view_mode == 'dual':
            p_joint = 0.55 * pa + 0.45 * pr
            hs_out = np.hstack([hs_a, hs_r])
            ht_out = np.hstack([ht_a, ht_r])
            attn_out = 0.55 * attn_a + 0.45 * attn_r if (attn_a is not None and attn_r is not None) else None
        elif view_mode == 'amplitude':
            p_joint, hs_out, ht_out, attn_out = pa, hs_a, ht_a, attn_a
        else:
            p_joint, hs_out, ht_out, attn_out = pr, hs_r, ht_r, attn_r

        if r < n_rounds - 1 and use_cross_attn:
            ent_j = -(p_joint * np.log(np.clip(p_joint, 1e-8, 1.0))).sum(axis=-1)
            cert_j = (np.clip(1.0 - ent_j / math.log(K_cls), 0.0, 1.0)) ** 2
            if view_mode == 'dual':
                agree_views = (pa.argmax(1) == pr.argmax(1)).astype(np.float64)
                w_co = cert_j * (0.20 + 0.80 * agree_views)
            else:
                w_co = cert_j
            w_use = safe_gentle_class_balance(w_co, p_joint, power=0.30) if use_gentle_bal else w_co

            if view_mode in ('dual', 'amplitude'):
                x_twin_a = build_class_filtered_twin(attn_a, xs_a, ys, p_joint)
                xt_a_curr = solve_virtual_pair_drift_map(xt_a_init, x_twin_a, w_use, lam=0.55, renorm=False)
            if view_mode in ('dual', 'ray'):
                x_twin_r = build_class_filtered_twin(attn_r, xs_r, ys, p_joint)
                xt_r_curr = solve_virtual_pair_drift_map(xt_r_init, x_twin_r, w_use, lam=0.25, renorm=True)

    preds = p_joint.argmax(axis=1)

    if return_extras:
        cls_attn = np.zeros((K_cls, K_cls), dtype=np.float64)
        if attn_out is not None:
            for ct in range(K_cls):
                mt = preds == ct
                if mt.any():
                    for cs in range(K_cls):
                        ms = ys == cs
                        if ms.any():
                            cls_attn[ct, cs] = attn_out[np.ix_(mt, ms)].sum(axis=1).mean()
        return preds, p_joint, hs_out, ht_out, cls_attn, (z_drift, w_align)
    return preds


def train_eval_corn_fold_cd_att_dcae(
    raw: list[np.ndarray],
    targets: np.ndarray,
    tr_idx: np.ndarray,
    fold: int,
    seed: int,
    protocol: str = 'transductive',
    x_scaling: str = 'source-train',
    n_heads: int = 4,
    k_sub: int = 18,
    use_subspace_bridge: bool = True,
    use_cross_attn: bool = True,
    return_extras: bool = False,
):
    torch.manual_seed(seed * 100 + fold)
    np.random.seed(seed * 100 + fold)
    train, test, _ = corn_split(tr_idx, fold, budget=7)
    scaler = StandardScaler().fit(np.vstack(raw) if x_scaling == 'all-unlabelled' else raw[0][train])
    y_scaler = StandardScaler().fit(targets[train])
    xs = [scaler.transform(v) / 2.0 for v in raw]
    ys_tr = y_scaler.transform(targets[train])

    Xm_ref = xs[0] if protocol == 'transductive' else xs[0][train]
    mu_m = Xm_ref.mean(axis=0, keepdims=True)
    _, sv, Vt = la.svd(Xm_ref - mu_m, full_matrices=False)
    k = min(k_sub, len(sv))
    Pm = torch.tensor(Vt[:k].T, dtype=torch.float32)
    sd = torch.tensor(sv[:k] / math.sqrt(max(len(Xm_ref) - 1, 1)), dtype=torch.float32).clamp_min(1e-4)
    mu_t = torch.tensor(mu_m, dtype=torch.float32)
    proj = lambda x: ((x - mu_t) @ Pm) / sd

    xb_te = []
    for dev in [1, 2]:
        if use_subspace_bridge:
            Xs_ref = xs[dev] if protocol == 'transductive' else xs[dev][train]
            mm, ms, T = compute_corn_subspace_bridge(Xm_ref, Xs_ref, k_sub=k, reg=5e-3)
            xb_te.append(torch.tensor((xs[dev][test] - ms) @ T + mm, dtype=torch.float32))
        else:
            xb_te.append(torch.tensor(xs[dev][test], dtype=torch.float32))

    xm = torch.tensor(xs[0][train], dtype=torch.float32)
    ym = torch.tensor(ys_tr, dtype=torch.float32)
    zm = proj(xm)

    reg = Ridge(alpha=1.0).fit(zm.numpy(), ys_tr)
    preds = []
    zt_list = []
    attn_mats = []

    if use_cross_attn:
        catt = CrossDomainMemoryAttention(d_in=k, n_heads=n_heads, d_head=8, init_temp=4.0, csls_k_w=0.0)
        opt = torch.optim.AdamW(catt.parameters(), lr=4e-3, weight_decay=2e-3)
        for _ in range(120):
            y_loo, _ = catt(zm, zm, ym, mask_self=True)
            loss = F.mse_loss(y_loo, ym)
            opt.zero_grad()
            loss.backward()
            opt.step()
        catt.eval()
        with torch.inference_mode():
            for d in range(2):
                zt = proj(xb_te[d])
                zt_list.append(zt.numpy())
                y_r = reg.predict(zt.numpy())
                y_a, aw = catt(zt, zm, ym, mask_self=False)
                attn_mats.append(aw.numpy())
                preds.append(y_scaler.inverse_transform(0.75 * y_r + 0.25 * y_a.numpy()))
    else:
        for d in range(2):
            zt = proj(xb_te[d])
            zt_list.append(zt.numpy())
            preds.append(y_scaler.inverse_transform(reg.predict(zt.numpy())))

    if return_extras:
        return preds, zm.numpy(), zt_list, attn_mats
    return preds
