"""Systematic exploration of Pure Deep Drift-Conditioned Cross-Domain Attention DCAE on UCI (B=0, 5 seeds).

NO DANN, NO CDAN, NO adversarial discriminators — 100% pure DCAE + Cross-Domain Attention!
Tests:
  v1: Drift-Conditioned Decoder + Sensor-wise Affine Drift Adapter + Clean-Twin Reconstruction (no blind CORAL)
  v2: v1 + Class-Balanced Cross-Domain Memory Attention + Mutual Cycle Virtual Standards
  v3: arcsinh-normalized space (amplitude-preserving) + Drift-Conditioned DCAE + Cross-Domain Attention
  v4: Dual-View (arcsinh + directional ray) Drift-Conditioned Cross-Domain Attention DCAE
  v5: v4 w/o Attention (ablation check!)
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import numpy as np
import scipy.io as sio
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


def prep_views(raw_s: np.ndarray, raw_t: np.ndarray):
    """Leakage-free preprocessing: source-only stats for both arcsinh and Clifford-Tuma rays."""
    # View A: arcsinh standardized by source (suppresses Batch 2 spikes, preserves concentration amplitude)
    as_s = np.arcsinh(raw_s)
    as_t = np.arcsinh(raw_t)
    mu_a = as_s.mean(axis=0, keepdims=True)
    sd_a = as_s.std(axis=0, keepdims=True) + 1e-6
    xa_s = ((as_s - mu_a) / sd_a).astype(np.float32)
    xa_t = ((as_t - mu_a) / sd_a).astype(np.float32)
    # Clip extreme out-of-distribution sensor faults gently (purely numerical safety)
    xa_s = np.clip(xa_s, -10.0, 10.0)
    xa_t = np.clip(xa_t, -10.0, 10.0)

    # View B: Clifford-Tuma signed-log directional unit rays
    ls_s = np.sign(raw_s) * np.log1p(np.abs(raw_s))
    ls_t = np.sign(raw_t) * np.log1p(np.abs(raw_t))
    mu_l = ls_s.mean(axis=0, keepdims=True)
    sd_l = ls_s.std(axis=0, keepdims=True) + 1e-6
    z_s = (ls_s - mu_l) / sd_l
    z_t = (ls_t - mu_l) / sd_l
    xr_s = (z_s / (np.linalg.norm(z_s, axis=1, keepdims=True) + 1e-6)).astype(np.float32)
    xr_t = (z_t / (np.linalg.norm(z_t, axis=1, keepdims=True) + 1e-6)).astype(np.float32)
    return xa_s, xa_t, xr_s, xr_t


class ClassBalancedCrossAttention(nn.Module):
    """Multi-Head Cross-Domain Attention with inverse-class-frequency balancing (fixes 3.3x Batch-1 imbalance)."""

    def __init__(self, d_in: int, n_heads: int = 4, d_head: int = 16, init_temp: float = 10.0):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_head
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
        logits = scale * torch.einsum('qhd,khd->hqk', Q, K)  # (H, Nq, Nk)
        if key_log_prior is not None:
            logits = logits + key_log_prior.view(1, 1, Nk)
        if mask_self and Nq == Nk:
            eye = torch.eye(Nq, dtype=torch.bool, device=h_q.device).unsqueeze(0)
            logits = logits.masked_fill(eye, -1e9)
        attn = F.softmax(logits, dim=-1).mean(dim=0)
        return attn @ v_mat, attn

    def sparse_self_attn(self, h_t: torch.Tensor, probs: torch.Tensor, k_nn: int = 15, alpha: float = 0.65, steps: int = 10):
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


class DeepDriftAttDCAE(nn.Module):
    """True Drift-Conditioned DCAE + Multi-Head Cross-Domain Attention.

    Explicitly separates:
    - Input target drift compensation layer: x_t_corr = (1 + a_t) * x_t + b_t
    - Shared nonlinear encoder E(x) -> h (drift-invariant gas manifold)
    - Drift-conditioned decoder: D_s(h_s) = D(h_s), D_t(h_t) = (1 + g_t) * D(h_t) + d_t
    - Multi-Head Cross-Domain Memory Attention discovering virtual paired transfer standards!
    """

    def __init__(self, d_in: int, d_latent: int = 96, n_heads: int = 4, num_classes: int = 6, norm_latent: bool = True):
        super().__init__()
        self.norm_latent = norm_latent
        # Target-domain learnable sensor drift compensation (initialized at identity!)
        self.enc_gamma_t = nn.Parameter(torch.zeros(1, d_in))
        self.enc_beta_t = nn.Parameter(torch.zeros(1, d_in))

        self.enc = nn.Sequential(
            nn.Linear(d_in, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(160, d_latent),
            nn.LayerNorm(d_latent),
        )
        self.dec = nn.Sequential(
            nn.Linear(d_latent, 160),
            nn.GELU(),
            nn.Linear(160, d_in),
        )
        # Drift-conditioned decoder parameters (Ke Yan DCAE core!)
        self.dec_gamma_t = nn.Parameter(torch.zeros(1, d_in))
        self.dec_beta_t = nn.Parameter(torch.zeros(1, d_in))

        self.cls_head = nn.Linear(d_latent, num_classes)
        self.cross_attn = ClassBalancedCrossAttention(d_latent, n_heads=n_heads, d_head=d_latent // n_heads)

    def compensate_target(self, xt: torch.Tensor) -> torch.Tensor:
        return (1.0 + 0.5 * torch.tanh(self.enc_gamma_t)) * xt + self.enc_beta_t

    def encode(self, x: torch.Tensor, is_target: bool = False) -> torch.Tensor:
        if is_target:
            x = self.compensate_target(x)
        h = self.enc(x)
        return F.normalize(h, p=2, dim=-1) if self.norm_latent else h

    def decode(self, h: torch.Tensor, is_target: bool = False) -> torch.Tensor:
        x_hat = self.dec(h)
        if is_target:
            x_hat = (1.0 + 0.5 * torch.tanh(self.dec_gamma_t)) * x_hat + self.dec_beta_t
        return x_hat


def _run_variant(args):
    variant, seed, batch, raw_s, ys, raw_t, yt = args
    torch.manual_seed(seed)
    np.random.seed(seed)
    xa_s, xa_t, xr_s, xr_t = prep_views(raw_s, raw_t)

    if variant in ('v1_ray_drift_dec', 'v2_ray_bal_virt'):
        Xs, Xt = xr_s, xr_t
        noise_std = 0.025
    elif variant == 'v3_arcsinh_dcae':
        Xs, Xt = xa_s, xa_t
        noise_std = 0.08
    else:  # v4_dual_dcae, v5_dual_wo_att
        # Scale ray by sqrt(128) so its per-dim variance matches standardized arcsinh (~1.0)
        Xs = np.concatenate([xa_s, xr_s * math.sqrt(128.0)], axis=1)
        Xt = np.concatenate([xa_t, xr_t * math.sqrt(128.0)], axis=1)
        noise_std = 0.06

    K_cls = int(ys.max()) + 1
    xs_t = torch.tensor(Xs, dtype=torch.float32)
    ys_t = torch.tensor(ys, dtype=torch.long)
    ys_oh = F.one_hot(ys_t, num_classes=K_cls).float()
    xt_t = torch.tensor(Xt, dtype=torch.float32)

    # Inverse class frequency log-prior for class-balanced attention
    counts = torch.bincount(ys_t, minlength=K_cls).float().clamp_min(1.0)
    inv_freq = (1.0 / counts)[ys_t]
    key_log_prior = torch.log(inv_freq / inv_freq.mean()) if variant != 'v1_ray_drift_dec' else None
    use_att = variant != 'v5_dual_wo_att'

    model = DeepDriftAttDCAE(d_in=Xs.shape[1], d_latent=96, n_heads=4, num_classes=K_cls, norm_latent=True)

    # Initialize target input mean-shift gently for non-ray views? No, let DCAE learn it purely from loss!
    # Wait: test zero-init vs moment-init? Keep zero-init first (pure gradient learning).
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    epochs = 140
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

    for ep in range(epochs):
        model.train()
        xt_sub = xt_t[torch.randperm(len(xt_t))[:512]] if len(xt_t) > 512 else xt_t
        xs_in = xs_t + noise_std * torch.randn_like(xs_t)
        xt_in = xt_sub + noise_std * torch.randn_like(xt_sub)

        hs = model.encode(xs_in, is_target=False)
        hs_clean = model.encode(xs_t, is_target=False)
        ht = model.encode(xt_in, is_target=True)

        # 1. Source classification
        loss_sup = F.cross_entropy(model.cls_head(hs * 6.0), ys_t, label_smoothing=0.03)

        # 2. Drift-Conditioned DCAE Reconstruction (source clean + target drift-conditioned!)
        rec_s = model.decode(hs, is_target=False)
        rec_t = model.decode(ht, is_target=True)
        loss_rec = F.smooth_l1_loss(rec_s, xs_t) + F.smooth_l1_loss(rec_t, xt_sub)

        # Regularize drift parameters gently so they don't collapse or explode
        loss_drift_reg = 0.02 * (
            model.enc_gamma_t.pow(2).mean() + model.enc_beta_t.pow(2).mean() +
            model.dec_gamma_t.pow(2).mean() + model.dec_beta_t.pow(2).mean()
        )
        loss = loss_sup + 1.5 * loss_rec + loss_drift_reg

        if use_att:
            # 3. Source LOO Cross-Attention metric training
            p_loo, attn_loo = model.cross_attn(hs, hs_clean, ys_oh, key_log_prior=key_log_prior, mask_self=True)
            x_loo = attn_loo @ xs_t
            loss_catt = F.nll_loss(p_loo.clamp_min(1e-8).log(), ys_t) + 0.5 * F.smooth_l1_loss(x_loo, xs_t)
            loss = loss + 0.8 * loss_catt

            # 4. Active Cross-Domain Virtual Calibration Standards (starts after warm-up)
            if ep >= 25:
                ramp = min(1.0, (ep - 25) / 35.0)
                p_t2s, attn_t2s = model.cross_attn(ht, hs_clean.detach(), ys_oh, key_log_prior=key_log_prior, mask_self=False)
                h_twin = F.normalize(attn_t2s @ hs_clean.detach(), p=2, dim=-1)
                x_twin = (attn_t2s @ xs_t).detach()

                ent = -(p_t2s * p_t2s.clamp_min(1e-8).log()).sum(dim=-1)
                cert = (1.0 - ent / math.log(K_cls)).clamp(0.0, 1.0).detach()

                with torch.no_grad():
                    p_head_t = F.softmax(model.cls_head(ht * 6.0), dim=-1)
                    agree = (p_t2s.argmax(-1) == p_head_t.argmax(-1)).float()
                    w_virt = (cert ** 2) * agree

                if w_virt.sum() > 2.0:
                    w_norm = w_virt / w_virt.sum()
                    # Latent alignment to virtual source twin (replaces paired DCAE's ||h_t - h_s||^2!)
                    cos_pull = ((1.0 - F.cosine_similarity(ht, h_twin.detach(), dim=-1)) * w_norm).sum()
                    # Clean-twin cross-domain reconstruction: D_source(h_t) ≈ x_twin!
                    x_clean_from_t = model.decode(ht, is_target=False)
                    twin_rec = (F.smooth_l1_loss(x_clean_from_t, x_twin, reduction='none').mean(dim=-1) * w_norm).sum()
                    # Bidirectional S -> T -> S cycle consistency
                    _, attn_s2t = model.cross_attn(hs_clean.detach(), ht, ht, mask_self=False)
                    p_cycle = (attn_s2t @ p_t2s).clamp_min(1e-8)
                    loss_cycle = F.nll_loss(p_cycle.log(), ys_t)

                    loss = loss + ramp * (1.2 * cos_pull + 0.6 * twin_rec + 0.4 * loss_cycle)

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.inference_mode():
        hs_f = model.encode(xs_t, is_target=False)
        ht_f = model.encode(xt_t, is_target=True)
        p_mlp = F.softmax(model.cls_head(ht_f * 6.0), dim=-1)
        clf = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(hs_f.numpy(), ys)
        p_lr = F.softmax(torch.tensor(clf.decision_function(ht_f.numpy()), dtype=torch.float32) * 2.0, dim=-1)

        if use_att:
            p_catt, _ = model.cross_attn(ht_f, hs_f, ys_oh, key_log_prior=key_log_prior, mask_self=False)
            p0 = 0.30 * p_lr + 0.30 * p_mlp + 0.40 * p_catt
            p_fin = model.cross_attn.sparse_self_attn(ht_f, p0, k_nn=15, alpha=0.65, steps=10)
        else:
            p_fin = 0.50 * p_lr + 0.50 * p_mlp

    preds = p_fin.argmax(dim=-1).numpy()
    return variant, seed, batch, float(accuracy_score(yt, preds))


if __name__ == '__main__':
    mat = sio.loadmat(ROOT / 'data/UciData.mat')
    raw = list(mat['data'][0])
    labels = [a.ravel().astype(np.int64) - 1 for a in mat['label'][0]]

    variants = ('v1_ray_drift_dec', 'v2_ray_bal_virt', 'v3_arcsinh_dcae', 'v4_dual_dcae', 'v5_dual_wo_att')
    tasks = [(v, s, b + 1, raw[0], labels[0], raw[b], labels[b]) for v in variants for s in SEEDS for b in range(1, 10)]
    res = {v: {} for v in variants}
    pb = {v: {b: [] for b in range(2, 11)} for v in variants}

    with ProcessPoolExecutor(max_workers=10) as pool:
        for v, s, b, acc in pool.map(_run_variant, tasks):
            res[v].setdefault(s, []).append(acc)
            pb[v][b].append(acc)

    means = {}
    for v in variants:
        sm = [float(np.mean(res[v][s])) for s in SEEDS]
        means[v] = sm
        bl = [round(float(np.mean(pb[v][b])) * 100, 1) for b in range(2, 11)]
        print(f"[{v:18s}] Mean = {np.mean(sm):.4%} ± {np.std(sm, ddof=1):.4%} | B2..10={bl}", flush=True)
    p = stats.ttest_rel(means['v4_dual_dcae'], means['v5_dual_wo_att']).pvalue
    print(f"Paired t-test v4_dual_dcae vs v5_dual_wo_att: p = {p:.6f}", flush=True)
