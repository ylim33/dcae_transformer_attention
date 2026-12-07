"""Breakthrough Experiment v6: Pushing Pure CD-AttDCAE from 80.90% to 83%+ on UCI (B=0, 5 seeds).

100% Pure DCAE + Cross-Domain Attention (ZERO DANN, ZERO CDAN, ZERO LC!).
Upgrades over d3_resid_proto_csls (80.90% ± 1.21%):
1. Class-Balanced Virtual-Standard Weighting inside solve_virtual_pair_drift_map:
   Prevents 2 easy gases from dominating 85% of the regression weight on heavily drifted B7/B9/B10,
   while giving 0 weight to absent classes (B3-B5 remain 100% label-shift-free!).
2. Batch-Size-Adaptive k_nn in Sparse Target Self-Attention (10 for N=161 -> 45 for N=3600).
3. 4-Round Progressive Residual Annealing (lam smoothly relaxes as virtual standards purify).
4. Virtual-Standard Clean-Twin Cross-Reconstruction inside DCAE (D_source(h_t) ~ x_twin) +
   Stronger CSLS Hubness Correction + Prototype-Augmented Cross-Domain Attention.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import numpy as np
import scipy.io as sio
import scipy.linalg as la
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2, 3, 4]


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


def prep_dual_views(raw_s: np.ndarray, raw_t: np.ndarray):
    a, b = np.arcsinh(raw_s), np.arcsinh(raw_t)
    mu_a, sd_a = a.mean(0, keepdims=True), a.std(0, keepdims=True) + 1e-6
    xs_a = np.clip((a - mu_a) / sd_a, -10.0, 10.0)
    xt_a_src = np.clip((b - mu_a) / sd_a, -10.0, 10.0)
    xt_a_adabn = np.clip((b - b.mean(0, keepdims=True)) / (b.std(0, keepdims=True) + 1e-6), -10.0, 10.0)
    sh_b = float(np.clip(8.0 / (8.0 + len(raw_t)), 0.04, 0.25))
    xt_a_blk = np.clip(_sensor_block_coral(xs_a, xt_a_adabn, shrink=sh_b), -10.0, 10.0)

    ls = np.sign(raw_s) * np.log1p(np.abs(raw_s))
    lt = np.sign(raw_t) * np.log1p(np.abs(raw_t))
    mu_l, sd_l = ls.mean(0, keepdims=True), ls.std(0, keepdims=True) + 1e-6
    zs, zt = (ls - mu_l) / sd_l, (lt - mu_l) / sd_l
    xs_r = zs / (np.linalg.norm(zs, axis=1, keepdims=True) + 1e-6)
    xt_r = zt / (np.linalg.norm(zt, axis=1, keepdims=True) + 1e-6)

    sim_ss = xs_r @ xs_r.T
    np.fill_diagonal(sim_ss, -1.0)
    d_src = 1.0 - sim_ss.max(axis=1)
    z_drift = (float((1.0 - (xt_r @ xs_r.T).max(axis=1)).mean()) - float(d_src.mean())) / float(d_src.std() + 1e-6)
    w_al = float(np.clip((z_drift - 2.5) / 3.0, 0.0, 1.0))

    sh_g = float(np.clip(64.0 / (64.0 + len(raw_t)), 0.02, 0.40))
    xt_r_glb = _shrinkage_coral(xs_r, xt_r, sh_g)
    xt_r_blk = _sensor_block_coral(xs_r, xt_r, sh_b)

    w_a = float(np.clip((z_drift - 1.5) / 2.5, 0.25, 1.0))
    xt_a_init = (1.0 - w_a) * xt_a_src + w_a * (0.5 * xt_a_adabn + 0.5 * xt_a_blk)
    xt_r_init = (1.0 - w_al) * xt_r + w_al * (0.65 * xt_r_glb + 0.35 * xt_r_blk)
    xt_r_init /= (np.linalg.norm(xt_r_init, axis=1, keepdims=True) + 1e-6)

    return (
        xs_a.astype(np.float32),
        xt_a_init.astype(np.float32),
        xs_r.astype(np.float32),
        xt_r_init.astype(np.float32),
    )


def class_balance_weights(w_co: np.ndarray, p_joint: np.ndarray, power: float = 0.70) -> np.ndarray:
    """Softly balance virtual-standard regression weights across PRESENT predicted classes.

    Absent classes have mass ~ 0 and get zero weight; heavily drifted present classes are no longer
    drowned out by 1-2 easiest classes when solving the 128x128 drift operator!
    """
    pred = p_joint.argmax(axis=1)
    K = p_joint.shape[1]
    w_bal = w_co.copy()
    for c in range(K):
        mask = (pred == c)
        mass = float(w_co[mask].sum())
        if mass > 1.0:
            w_bal[mask] = w_co[mask] / (mass ** power)
    return w_bal


def solve_virtual_pair_drift_map(
    Xt_ref: np.ndarray,
    X_twin: np.ndarray,
    weights: np.ndarray,
    lam: float = 0.5,
    renorm: bool = False,
) -> np.ndarray:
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
    filt = attn_t2s * np.clip(p_joint[:, ys], 1e-6, 1.0)
    filt = filt / np.maximum(filt.sum(axis=1, keepdims=True), 1e-8)
    return (filt @ xs).astype(np.float32)


class CrossDomainMemoryAttention(nn.Module):
    def __init__(self, d_in: int, n_heads: int = 4, d_head: int = 16, init_temp: float = 10.0, csls_k_w: float = 0.65):
        super().__init__()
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

    def forward(self, h_q, h_k, v_mat, key_log_prior=None, mask_self=False):
        Nq, Nk = len(h_q), len(h_k)
        scale = self.log_temp.exp().clamp(2.0, 25.0)
        Q = F.normalize(self.W_q(h_q).view(Nq, self.n_heads, self.d_head), p=2, dim=-1)
        K = F.normalize(self.W_k(h_k).view(Nk, self.n_heads, self.d_head), p=2, dim=-1)
        sim = torch.einsum('qhd,khd->hqk', Q, K)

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
            eye = torch.eye(Nq, dtype=torch.bool, device=h_q.device).unsqueeze(0)
            logits = logits.masked_fill(eye, -1e9)
        attn = F.softmax(logits, dim=-1).mean(dim=0)
        return attn @ v_mat, attn

    def sparse_self_attn(self, h_t, probs, alpha=0.70, steps=12):
        Nt = len(h_t)
        if Nt <= 4:
            return probs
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
        P = probs
        for _ in range(steps):
            P = alpha * (S @ P) + (1.0 - alpha) * probs
            P = P / P.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return P


class DriftAttDCAE(nn.Module):
    def __init__(self, d_in: int = 128, d_latent: int = 96, n_heads: int = 4, num_classes: int = 6, csls_k_w: float = 0.65):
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
            d_latent, n_heads=n_heads, d_head=max(d_latent // n_heads, 8), csls_k_w=csls_k_w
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
    epochs: int = 75,
    is_ray: bool = False,
    csls_k_w: float = 0.65,
    use_twin_rec: bool = False,
    use_proto_anchor: bool = False,
    prev_twin: np.ndarray | None = None,
    prev_w: np.ndarray | None = None,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    K_cls = int(ys.max()) + 1
    xs_t = torch.tensor(Xs, dtype=torch.float32)
    ys_t = torch.tensor(ys, dtype=torch.long)
    ys_oh = F.one_hot(ys_t, num_classes=K_cls).float()
    xt_t = torch.tensor(Xt_in, dtype=torch.float32)
    twin_t = torch.tensor(prev_twin, dtype=torch.float32) if prev_twin is not None else None
    tw_t = torch.tensor(prev_w, dtype=torch.float32) if prev_w is not None else None

    counts = torch.bincount(ys_t, minlength=K_cls).float().clamp_min(1.0)
    inv_f = (1.0 / counts)[ys_t]
    key_log_prior = torch.log(inv_f / inv_f.mean())

    noise_std = 0.025 if is_ray else 0.08
    d_lat = 64 if is_ray else 96
    model = DriftAttDCAE(d_in=Xs.shape[1], d_latent=d_lat, n_heads=4, num_classes=K_cls, csls_k_w=csls_k_w)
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
        rs = model.decode(hs, False)
        rt = model.decode(ht, True)
        if is_ray:
            loss_rec = 2.0 * (F.mse_loss(F.normalize(rs, dim=-1), xs_t) + F.mse_loss(F.normalize(rt, dim=-1), xt_sub))
        else:
            loss_rec = 1.0 * (F.smooth_l1_loss(rs, xs_t) + F.smooth_l1_loss(rt, xt_sub))
        loss = loss_sup + loss_rec

        # Optional Clean-Twin Cross-Domain Reconstruction (D_source(h_t) ~ x_twin, generalizing paired DCAE!)
        if use_twin_rec and twin_t is not None and tw_t is not None:
            tw_sub = tw_t[idx_t]
            if tw_sub.sum() > 1e-4:
                wn = tw_sub / tw_sub.sum()
                r_clean_t = model.decode(ht, False)
                if is_ray:
                    r_clean_t = F.normalize(r_clean_t, dim=-1)
                    x_tw_sub = F.normalize(twin_t[idx_t], dim=-1)
                    per_s = (r_clean_t - x_tw_sub).pow(2).mean(dim=-1)
                    loss = loss + 1.5 * (per_s * wn).sum()
                else:
                    per_s = F.smooth_l1_loss(r_clean_t, twin_t[idx_t], reduction='none').mean(dim=-1)
                    loss = loss + 0.6 * (per_s * wn).sum()

        p_loo, attn_loo = model.cross_attn(hs, hs_clean, ys_oh, key_log_prior=key_log_prior, mask_self=True)
        x_loo = attn_loo @ xs_t
        rec_loo = 2.0 * F.mse_loss(F.normalize(x_loo, dim=-1), xs_t) if is_ray else 0.5 * F.smooth_l1_loss(x_loo, xs_t)
        loss = loss + 0.8 * (F.nll_loss(p_loo.clamp_min(1e-8).log(), ys_t) + rec_loo)

        if ep >= 18:
            ramp = min(1.0, (ep - 18) / 28.0)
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

            if len(xt_sub) > 12:
                with torch.no_grad():
                    xt_u = F.normalize(xt_sub, dim=-1)
                    sim_in = xt_u @ xt_u.T
                    sim_in.fill_diagonal_(-1e9)
                    _, top_i = torch.topk(sim_in, k=min(8, len(xt_sub) - 1), dim=-1)
                p_nb = p_t2s[top_i].mean(dim=1).detach()
                loss = loss + ramp * 0.35 * F.kl_div(p_t2s.clamp_min(1e-8).log(), p_nb, reduction='batchmean')

            # Class-Conditional Latent Prototype Alignment (present classes only -> label-shift-free!)
            proto_loss = 0.0
            n_active = 0
            w_mat = p_t2s.detach() * (cert ** 2).unsqueeze(-1)
            for c in range(K_cls):
                mass_c = w_mat[:, c].sum()
                if mass_c > 3.0:
                    mu_s_c = F.normalize(hs_clean[ys_t == c].mean(dim=0, keepdim=True), dim=-1).detach()
                    mu_t_c = F.normalize((w_mat[:, c:c+1] * ht).sum(dim=0, keepdim=True) / mass_c, dim=-1)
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
        p_catt, attn_t2s_f = model.cross_attn(ht_f, hs_f, ys_oh, key_log_prior=key_log_prior, mask_self=False)

        if use_proto_anchor:
            # Prototype-level cosine attention (immune to within-class density imbalance!)
            protos = torch.stack([F.normalize(hs_f[ys_t == c].mean(dim=0), dim=-1) for c in range(K_cls)], dim=0)
            p_proto = F.softmax((ht_f @ protos.T) * 10.0, dim=-1)
            p0 = 0.25 * p_lr + 0.20 * p_mlp + 0.35 * p_catt + 0.20 * p_proto
        else:
            p0 = 0.30 * p_lr + 0.25 * p_mlp + 0.45 * p_catt

        p_fin = model.cross_attn.sparse_self_attn(ht_f, p0, alpha=0.70, steps=12)
        return p_fin.numpy(), attn_t2s_f.numpy()


def _worker(args):
    variant, seed, batch, raw_s, ys, raw_t, yt = args
    xs_a, xt_a_init, xs_r, xt_r_init = prep_dual_views(raw_s, raw_t)
    K_cls = int(ys.max()) + 1

    n_rounds = 3 if variant == 'e1_cbal_aknn' else 4
    use_twin_rec = variant in ('e3_cbal_twinrec', 'e4_cbal_twinrec_proto')
    use_proto_anchor = variant == 'e4_cbal_twinrec_proto'
    csls_k_w = 0.80 if variant == 'e4_cbal_twinrec_proto' else 0.65

    lam_a_sched = [0.55, 0.55] if n_rounds == 3 else [0.60, 0.35, 0.20]
    lam_r_sched = [0.25, 0.25] if n_rounds == 3 else [0.30, 0.18, 0.10]

    xt_a_curr = xt_a_init.copy()
    xt_r_curr = xt_r_init.copy()
    prev_tw_a, prev_tw_r, prev_w = None, None, None

    for r in range(n_rounds):
        pa, attn_a = fit_dcae_round(
            xs_a, ys, xt_a_curr, seed=seed + r * 17, epochs=75, is_ray=False,
            csls_k_w=csls_k_w, use_twin_rec=use_twin_rec, use_proto_anchor=use_proto_anchor,
            prev_twin=prev_tw_a, prev_w=prev_w,
        )
        pr, attn_r = fit_dcae_round(
            xs_r, ys, xt_r_curr, seed=seed + r * 17 + 5, epochs=75, is_ray=True,
            csls_k_w=csls_k_w, use_twin_rec=use_twin_rec, use_proto_anchor=use_proto_anchor,
            prev_twin=prev_tw_r, prev_w=prev_w,
        )
        p_joint = 0.55 * pa + 0.45 * pr

        if r < n_rounds - 1:
            ent_j = -(p_joint * np.log(np.clip(p_joint, 1e-8, 1.0))).sum(axis=-1)
            cert_j = (np.clip(1.0 - ent_j / math.log(K_cls), 0.0, 1.0)) ** 2
            agree_views = (pa.argmax(1) == pr.argmax(1)).astype(np.float64)
            w_co = cert_j * (0.20 + 0.80 * agree_views)
            w_bal = class_balance_weights(w_co, p_joint, power=0.70)

            x_twin_a = build_class_filtered_twin(attn_a, xs_a, ys, p_joint)
            x_twin_r = build_class_filtered_twin(attn_r, xs_r, ys, p_joint)

            xt_a_curr = solve_virtual_pair_drift_map(xt_a_init, x_twin_a, w_bal, lam=lam_a_sched[r], renorm=False)
            xt_r_curr = solve_virtual_pair_drift_map(xt_r_init, x_twin_r, w_bal, lam=lam_r_sched[r], renorm=True)
            prev_tw_a, prev_tw_r, prev_w = x_twin_a, x_twin_r, w_bal.astype(np.float32)

    return variant, seed, batch, float(accuracy_score(yt, p_joint.argmax(1)))


if __name__ == '__main__':
    mat = sio.loadmat(ROOT / 'data/UciData.mat')
    raw = list(mat['data'][0])
    labels = [a.ravel().astype(np.int64) - 1 for a in mat['label'][0]]

    variants = ('e1_cbal_aknn', 'e2_cbal_anneal_r4', 'e3_cbal_twinrec', 'e4_cbal_twinrec_proto')
    with ProcessPoolExecutor(max_workers=12) as pool:
        for v in variants:
            tasks = [(v, s, b + 1, raw[0], labels[0], raw[b], labels[b]) for s in SEEDS for b in range(1, 10)]
            res_v = {}
            pb_v = {b: [] for b in range(2, 11)}
            for _, s, b, acc in pool.map(_worker, tasks):
                res_v.setdefault(s, []).append(acc)
                pb_v[b].append(acc)
            sm = [float(np.mean(res_v[s])) for s in SEEDS]
            bl = [round(float(np.mean(pb_v[b])) * 100, 1) for b in range(2, 11)]
            print(f"[{v:22s}] Mean = {np.mean(sm):.4%} ± {np.std(sm, ddof=1):.4%} | B2..10={bl}", flush=True)
