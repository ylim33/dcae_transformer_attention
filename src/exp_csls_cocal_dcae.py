"""Breakthrough Experiment v4: CSLS Hubness-Corrected Co-Calibrated Dual-View Virtual-Standard CD-AttDCAE.

100% Pure DCAE + Cross-Domain Attention (ZERO DANN, ZERO CDAN, ZERO LC, ZERO adversarial discriminators!).
Targets 80-85% on UCI B=0 by fixing the 3 exact bottlenecks found in v3 (77.65%):
1. Class-Filtered Co-Calibrated Virtual Twins:
   A_tilde(i, j) = norm( A(i, j) * p_joint(i, y_j) )
   View A (Amplitude arcsinh) & View B (Directional Ray) genuinely share consensus posteriors to purify
   each other's virtual transfer standards (rescuing B4 and B7 simultaneously!).
2. CSLS Hubness-Corrected Cross-Domain Attention (2*sim - alpha*(r_q + r_k)):
   Breaks attention hubness collapse on severely drifted batches (B7, B9, B10) WITHOUT forcing
   absent classes on B3-B5!
3. Physics-Gated Dual-View Initialization (prevents over-whitening tiny/skewed B4 and preserves B7).
4. Virtual-Standard Supervision in Rounds 2-3 (generalizing Ke Yan's paired DCAE directly to B=0!).
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import numpy as np
import scipy.io as sio
import scipy.linalg as la
from scipy import stats
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2, 3, 4]


# ---------------------------------------------------------------------------
# Leakage-free physics-guided preprocessing
# ---------------------------------------------------------------------------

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


def _sensor_block_coral(Xs: np.ndarray, Xt: np.ndarray, shrink: float) -> np.ndarray:
    Xt_out = np.zeros_like(Xt)
    for s in range(16):
        sl = slice(s * 8, (s + 1) * 8)
        Xt_out[:, sl] = _shrinkage_coral(Xs[:, sl], Xt[:, sl], shrink=shrink)
    return Xt_out


def prep_dual_views(raw_s: np.ndarray, raw_t: np.ndarray, use_zgate_views: bool = False):
    """Returns (xs_a, xt_a_base, xt_a_init, xs_r, xt_r_base, xt_r_init, z_drift)."""
    # View A: arcsinh (amplitude-preserving)
    a, b = np.arcsinh(raw_s), np.arcsinh(raw_t)
    mu_a, sd_a = a.mean(0, keepdims=True), a.std(0, keepdims=True) + 1e-6
    xs_a = np.clip((a - mu_a) / sd_a, -10.0, 10.0)
    xt_a_src = np.clip((b - mu_a) / sd_a, -10.0, 10.0)
    xt_a_adabn = np.clip((b - b.mean(0, keepdims=True)) / (b.std(0, keepdims=True) + 1e-6), -10.0, 10.0)
    sh_b = float(np.clip(8.0 / (8.0 + len(raw_t)), 0.04, 0.25))
    xt_a_blk = np.clip(_sensor_block_coral(xs_a, xt_a_adabn, shrink=sh_b), -10.0, 10.0)

    # View B: Clifford-Tuma signed-log directional unit ray
    ls = np.sign(raw_s) * np.log1p(np.abs(raw_s))
    lt = np.sign(raw_t) * np.log1p(np.abs(raw_t))
    mu_l, sd_l = ls.mean(0, keepdims=True), ls.std(0, keepdims=True) + 1e-6
    zs, zt = (ls - mu_l) / sd_l, (lt - mu_l) / sd_l
    xs_r = zs / (np.linalg.norm(zs, axis=1, keepdims=True) + 1e-6)
    xt_r = zt / (np.linalg.norm(zt, axis=1, keepdims=True) + 1e-6)

    # Parameter-free Source LOO drift z-score
    sim_ss = xs_r @ xs_r.T
    np.fill_diagonal(sim_ss, -1.0)
    d_src = 1.0 - sim_ss.max(axis=1)
    z_drift = (float((1.0 - (xt_r @ xs_r.T).max(axis=1)).mean()) - float(d_src.mean())) / float(d_src.std() + 1e-6)
    w_al = float(np.clip((z_drift - 2.5) / 3.0, 0.0, 1.0))

    sh_g = float(np.clip(64.0 / (64.0 + len(raw_t)), 0.02, 0.40))
    xt_r_glb = _shrinkage_coral(xs_r, xt_r, sh_g)
    xt_r_blk = _sensor_block_coral(xs_r, xt_r, sh_b)

    if use_zgate_views:
        # Gentle drift-gated AdaBN/Block for View A (avoids over-whitening tiny/low-drift batches!)
        w_a = float(np.clip((z_drift - 1.5) / 2.5, 0.25, 1.0))
        xt_a_init = (1.0 - w_a) * xt_a_src + w_a * (0.5 * xt_a_adabn + 0.5 * xt_a_blk)
        # Physics-weighted ray init (more per-sensor block, less destructive global CORAL!)
        xt_r_init = (1.0 - w_al) * xt_r + w_al * (0.35 * xt_r_glb + 0.65 * xt_r_blk)
    else:
        xt_a_init = xt_a_blk
        xt_r_init = (1.0 - w_al) * xt_r + w_al * (0.65 * xt_r_glb + 0.35 * xt_r_blk)

    xt_r_init /= (np.linalg.norm(xt_r_init, axis=1, keepdims=True) + 1e-6)
    return (
        xs_a.astype(np.float32),
        xt_a_adabn.astype(np.float32),
        xt_a_init.astype(np.float32),
        xs_r.astype(np.float32),
        xt_r.astype(np.float32),
        xt_r_init.astype(np.float32),
        z_drift,
    )


def solve_virtual_pair_drift_map(
    Xt_base: np.ndarray,
    X_twin: np.ndarray,
    weights: np.ndarray,
    lam: float = 0.6,
    renorm: bool = False,
) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(w.sum())
    if w_sum < 1e-6:
        return Xt_base.copy()
    wn = w / w_sum

    Xt64 = Xt_base.astype(np.float64)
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
    """Class-filtered sample-level attention twin: A_tilde(i, j) = norm(A(i, j) * p_joint(i, y_j))."""
    # p_joint[:, ys] has shape (Nt, Ns): probability of each source sample's class for each target sample
    filt = attn_t2s * np.clip(p_joint[:, ys], 1e-6, 1.0)
    row_sum = filt.sum(axis=1, keepdims=True)
    filt = filt / np.maximum(row_sum, 1e-8)
    return (filt @ xs).astype(np.float32)


# ---------------------------------------------------------------------------
# CSLS Hubness-Corrected Cross-Domain Attention DCAE
# ---------------------------------------------------------------------------

class CrossDomainMemoryAttention(nn.Module):
    def __init__(self, d_in: int, n_heads: int = 4, d_head: int = 16, init_temp: float = 10.0, use_csls: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_head
        self.use_csls = use_csls
        self.W_q = nn.Linear(d_in, n_heads * d_head, bias=False)
        self.W_k = nn.Linear(d_in, n_heads * d_head, bias=False)
        with torch.no_grad():
            w = F.normalize(torch.randn(n_heads * d_head, d_in), dim=-1)
            self.W_q.weight.copy_(w)
            self.W_k.weight.copy_(w)
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp)))

    def forward(self, h_q, h_k, v_mat, key_log_prior=None, mask_self=False):
        Nq, Nk = len(h_q), len(h_k)
        scale = self.log_temp.exp().clamp(2.0, 25.0)
        Q = F.normalize(self.W_q(h_q).view(Nq, self.n_heads, self.d_head), p=2, dim=-1)
        K = F.normalize(self.W_k(h_k).view(Nk, self.n_heads, self.d_head), p=2, dim=-1)
        sim = torch.einsum('qhd,khd->hqk', Q, K)  # (H, Nq, Nk)

        if self.use_csls and not mask_self and Nq >= 16 and Nk >= 16:
            # CSLS Hubness-Corrected Cross-Domain Similarity (breaks hubness collapse without forcing absent classes!)
            with torch.no_grad():
                k_q = min(15, Nk)
                k_k = min(15, Nq)
                r_q = torch.topk(sim, k=k_q, dim=-1).values.mean(dim=-1, keepdim=True)  # (H, Nq, 1)
                r_k = torch.topk(sim, k=k_k, dim=-2).values.mean(dim=-2, keepdim=True)  # (H, 1, Nk)
            logits = scale * (sim - 0.5 * r_k - 0.25 * r_q)
        else:
            logits = scale * sim

        if key_log_prior is not None:
            logits = logits + key_log_prior.view(1, 1, Nk)
        if mask_self and Nq == Nk:
            eye = torch.eye(Nq, dtype=torch.bool, device=h_q.device).unsqueeze(0)
            logits = logits.masked_fill(eye, -1e9)
        attn = F.softmax(logits, dim=-1).mean(dim=0)
        return attn @ v_mat, attn

    def sparse_self_attn(self, h_t, probs, k_nn=15, alpha=0.70, steps=12):
        Nt = len(h_t)
        if Nt <= 4:
            return probs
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
        P = probs
        for _ in range(steps):
            P = alpha * (S @ P) + (1.0 - alpha) * probs
            P = P / P.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return P


class DriftAttDCAE(nn.Module):
    def __init__(self, d_in: int = 128, d_latent: int = 96, n_heads: int = 4, num_classes: int = 6, use_csls: bool = False):
        super().__init__()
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
            d_latent, n_heads=n_heads, d_head=max(d_latent // n_heads, 8), use_csls=use_csls
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.enc(x), p=2, dim=-1)

    def decode(self, h: torch.Tensor, is_target: bool = False) -> torch.Tensor:
        out = self.dec(h)
        if is_target:
            out = (1.0 + 0.4 * torch.tanh(self.dec_gamma_t)) * out + self.dec_beta_t
        return out


def fit_dcae_round(
    Xs: np.ndarray,
    ys: np.ndarray,
    Xt_in: np.ndarray,
    seed: int,
    epochs: int = 85,
    use_att: bool = True,
    use_csls: bool = False,
    is_ray: bool = False,
    virt_probs: np.ndarray | None = None,
    virt_weights: np.ndarray | None = None,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    K_cls = int(ys.max()) + 1
    xs_t = torch.tensor(Xs, dtype=torch.float32)
    ys_t = torch.tensor(ys, dtype=torch.long)
    ys_oh = F.one_hot(ys_t, num_classes=K_cls).float()
    xt_t = torch.tensor(Xt_in, dtype=torch.float32)
    vp_t = torch.tensor(virt_probs, dtype=torch.float32) if virt_probs is not None else None
    vw_t = torch.tensor(virt_weights, dtype=torch.float32) if virt_weights is not None else None

    counts = torch.bincount(ys_t, minlength=K_cls).float().clamp_min(1.0)
    inv_f = (1.0 / counts)[ys_t]
    key_log_prior = torch.log(inv_f / inv_f.mean())

    noise_std = 0.025 if is_ray else 0.08
    d_lat = 64 if is_ray else 96
    model = DriftAttDCAE(d_in=Xs.shape[1], d_latent=d_lat, n_heads=4, num_classes=K_cls, use_csls=use_csls)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

    for ep in range(epochs):
        model.train()
        idx_t = torch.randperm(len(xt_t))[:450] if len(xt_t) > 450 else torch.arange(len(xt_t))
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
        rs = model.decode(hs, False)
        rt = model.decode(ht, True)
        if is_ray:
            loss_rec = 2.0 * (F.mse_loss(F.normalize(rs, dim=-1), xs_t) + F.mse_loss(F.normalize(rt, dim=-1), xt_sub))
        else:
            loss_rec = 1.0 * (F.smooth_l1_loss(rs, xs_t) + F.smooth_l1_loss(rt, xt_sub))
        loss = loss_sup + loss_rec

        if use_att:
            p_loo, attn_loo = model.cross_attn(hs, hs_clean, ys_oh, key_log_prior=key_log_prior, mask_self=True)
            x_loo = attn_loo @ xs_t
            rec_loo = 2.0 * F.mse_loss(F.normalize(x_loo, dim=-1), xs_t) if is_ray else 0.5 * F.smooth_l1_loss(x_loo, xs_t)
            loss = loss + 0.8 * (F.nll_loss(p_loo.clamp_min(1e-8).log(), ys_t) + rec_loo)

            if ep >= 20:
                ramp = min(1.0, (ep - 20) / 30.0)
                p_t2s, attn_t2s = model.cross_attn(ht, hs_clean.detach(), ys_oh, key_log_prior=key_log_prior, mask_self=False)
                h_bar = F.normalize(attn_t2s @ hs_clean.detach(), p=2, dim=-1)
                ent = -(p_t2s * p_t2s.clamp_min(1e-8).log()).sum(dim=-1)
                cert = (1.0 - ent / math.log(K_cls)).clamp(0.0, 1.0).detach()

                with torch.no_grad():
                    p_head_t = F.softmax(model.cls_head(ht * 6.0), dim=-1)
                    agree = (p_t2s.argmax(-1) == p_head_t.argmax(-1)).float()
                    w_al = (cert ** 2) * agree

                if w_al.sum() > 2.0:
                    cos_pull = ((1.0 - F.cosine_similarity(ht, h_bar.detach(), dim=-1)) * w_al).sum() / w_al.sum()
                    _, attn_s2t = model.cross_attn(hs_clean.detach(), ht, ht, mask_self=False)
                    p_cycle = (attn_s2t @ p_t2s).clamp_min(1e-8)
                    loss_cycle = F.nll_loss(p_cycle.log(), ys_t)
                    loss = loss + ramp * (0.9 * cos_pull + 0.35 * loss_cycle)

                # In-Loop Target Self-Attention Manifold Smoothness
                if len(xt_sub) > 12:
                    with torch.no_grad():
                        xt_u = F.normalize(xt_sub, dim=-1)
                        sim_in = xt_u @ xt_u.T
                        sim_in.fill_diagonal_(-1e9)
                        _, top_i = torch.topk(sim_in, k=min(8, len(xt_sub) - 1), dim=-1)
                    p_nb = p_t2s[top_i].mean(dim=1).detach()
                    loss = loss + ramp * 0.35 * F.kl_div(p_t2s.clamp_min(1e-8).log(), p_nb, reduction='batchmean')

                # Optional Virtual-Standard Consensus Distillation (Rounds 2+)
                if vp_t is not None and vw_t is not None:
                    vw_sub = vw_t[idx_t]
                    if vw_sub.sum() > 1.0:
                        log_pt = F.log_softmax(model.cls_head(ht * 6.0), dim=-1)
                        ce_virt = -(vp_t[idx_t] * log_pt).sum(dim=-1)
                        loss = loss + ramp * 0.45 * ((ce_virt * vw_sub).sum() / vw_sub.sum())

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
        if use_att:
            p_catt, attn_t2s_f = model.cross_attn(ht_f, hs_f, ys_oh, key_log_prior=key_log_prior, mask_self=False)
            p0 = 0.30 * p_lr + 0.25 * p_mlp + 0.45 * p_catt
            p_fin = model.cross_attn.sparse_self_attn(ht_f, p0, k_nn=15, alpha=0.70, steps=12)
            return p_fin.numpy(), attn_t2s_f.numpy()
        else:
            p_fin = 0.50 * p_lr + 0.50 * p_mlp
            return p_fin.numpy(), None


def _worker(args):
    variant, seed, batch, raw_s, ys, raw_t, yt = args
    use_zgate_views = variant in ('c3_zgate_csls', 'c4_zgate_csls_distill', 'c5_dual_wo_att')
    use_csls = variant in ('c2_csls_ctwin', 'c3_zgate_csls', 'c4_zgate_csls_distill')
    use_distill = variant == 'c4_zgate_csls_distill'
    n_rounds = 4 if variant == 'c4_zgate_csls_distill' else 3

    xs_a, xt_a_base, xt_a_curr, xs_r, xt_r_base, xt_r_curr, _ = prep_dual_views(
        raw_s, raw_t, use_zgate_views=use_zgate_views
    )
    K_cls = int(ys.max()) + 1

    if variant == 'c5_dual_wo_att':
        pa, _ = fit_dcae_round(xs_a, ys, xt_a_curr, seed=seed, use_att=False, is_ray=False)
        pr, _ = fit_dcae_round(xs_r, ys, xt_r_curr, seed=seed + 5, use_att=False, is_ray=True)
        p_joint = 0.55 * pa + 0.45 * pr
        return variant, seed, batch, float(accuracy_score(yt, p_joint.argmax(1)))

    vp, vw = None, None
    for r in range(n_rounds):
        pa, attn_a = fit_dcae_round(
            xs_a, ys, xt_a_curr, seed=seed + r * 17, use_att=True, use_csls=use_csls,
            is_ray=False, virt_probs=vp, virt_weights=vw,
        )
        pr, attn_r = fit_dcae_round(
            xs_r, ys, xt_r_curr, seed=seed + r * 17 + 5, use_att=True, use_csls=use_csls,
            is_ray=True, virt_probs=vp, virt_weights=vw,
        )
        p_joint = 0.55 * pa + 0.45 * pr

        if r < n_rounds - 1:
            ent_j = -(p_joint * np.log(np.clip(p_joint, 1e-8, 1.0))).sum(axis=-1)
            cert_j = (np.clip(1.0 - ent_j / math.log(K_cls), 0.0, 1.0)) ** 2
            agree_views = (pa.argmax(1) == pr.argmax(1)).astype(np.float64)
            w_co = cert_j * (0.20 + 0.80 * agree_views)

            # Class-Filtered Co-Calibrated Virtual Twins: BOTH views share consensus posterior p_joint!
            x_twin_a = build_class_filtered_twin(attn_a, xs_a, ys, p_joint)
            x_twin_r = build_class_filtered_twin(attn_r, xs_r, ys, p_joint)

            xt_a_curr = solve_virtual_pair_drift_map(xt_a_base, x_twin_a, w_co, lam=0.8, renorm=False)
            xt_r_curr = solve_virtual_pair_drift_map(xt_r_base, x_twin_r, w_co, lam=0.4, renorm=True)
            if use_distill:
                vp = p_joint.astype(np.float32)
                vw = w_co.astype(np.float32)

    return variant, seed, batch, float(accuracy_score(yt, p_joint.argmax(1)))


if __name__ == '__main__':
    mat = sio.loadmat(ROOT / 'data/UciData.mat')
    raw = list(mat['data'][0])
    labels = [a.ravel().astype(np.int64) - 1 for a in mat['label'][0]]

    variants = ('c1_dual_ctwin', 'c2_csls_ctwin', 'c3_zgate_csls', 'c4_zgate_csls_distill', 'c5_dual_wo_att')
    tasks = [(v, s, b + 1, raw[0], labels[0], raw[b], labels[b]) for v in variants for s in SEEDS for b in range(1, 10)]
    res = {v: {} for v in variants}
    pb = {v: {b: [] for b in range(2, 11)} for v in variants}

    with ProcessPoolExecutor(max_workers=10) as pool:
        for v, s, b, acc in pool.map(_worker, tasks):
            res[v].setdefault(s, []).append(acc)
            pb[v][b].append(acc)

    means = {}
    for v in variants:
        sm = [float(np.mean(res[v][s])) for s in SEEDS]
        means[v] = sm
        bl = [round(float(np.mean(pb[v][b])) * 100, 1) for b in range(2, 11)]
        print(f"[{v:22s}] Mean = {np.mean(sm):.4%} ± {np.std(sm, ddof=1):.4%} | B2..10={bl}", flush=True)
    for v in variants[:-1]:
        p = stats.ttest_rel(means[v], means['c5_dual_wo_att']).pvalue
        print(f"Paired t-test {v:22s} vs c5_dual_wo_att: p = {p:.6f}", flush=True)
