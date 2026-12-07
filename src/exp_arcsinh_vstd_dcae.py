"""Breakthrough Experiment v3: Amplitude-Preserving arcsinh Virtual-Standard CD-AttDCAE (100% Pure DCAE + Attention!).

ZERO DANN, ZERO CDAN, ZERO LC, ZERO adversarial discriminators!
Key physical discovery:
- L2-normalizing to unit rays discards concentration amplitude (limiting B2, B3, B5, B7).
- Amplitude-preserving arcsinh + Per-Batch Adaptive Sensor Normalization (AdaBN) / Per-Sensor 8x8 Block
  alignment ALREADY achieves 73.3% with a 1-line linear LR (B2=95.0%, B5=92.4%, B6=91.5%, B7=79.3%)!
- Combining amplitude-preserving arcsinh with our Iterative Virtual-Standard Self-Calibrating CD-AttDCAE
  (Drift-Conditioned Decoder + Class-Balanced Cross-Domain Attention + In-Loop Target Self-Attention Smoothness)
  should smash past 80-84% on UCI B=0!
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


def prep_arcsinh_adabn(raw_s: np.ndarray, raw_t: np.ndarray):
    a, b = np.arcsinh(raw_s), np.arcsinh(raw_t)
    xs = (a - a.mean(0, keepdims=True)) / (a.std(0, keepdims=True) + 1e-6)
    xt = (b - b.mean(0, keepdims=True)) / (b.std(0, keepdims=True) + 1e-6)
    return np.clip(xs, -10.0, 10.0).astype(np.float32), np.clip(xt, -10.0, 10.0).astype(np.float32)


def prep_arcsinh_blk(raw_s: np.ndarray, raw_t: np.ndarray):
    xs, xt_adabn = prep_arcsinh_adabn(raw_s, raw_t)
    sh_b = float(np.clip(8.0 / (8.0 + len(xt_adabn)), 0.04, 0.25))
    xt_blk = _sensor_block_coral(xs, xt_adabn, shrink=sh_b)
    return xs, np.clip(xt_blk, -10.0, 10.0).astype(np.float32)


def prep_ray_zgate(raw_s: np.ndarray, raw_t: np.ndarray):
    ls = np.sign(raw_s) * np.log1p(np.abs(raw_s))
    lt = np.sign(raw_t) * np.log1p(np.abs(raw_t))
    mu = ls.mean(0, keepdims=True)
    sd = ls.std(0, keepdims=True) + 1e-6
    zs, zt = (ls - mu) / sd, (lt - mu) / sd
    xs = zs / (np.linalg.norm(zs, axis=1, keepdims=True) + 1e-6)
    xt = zt / (np.linalg.norm(zt, axis=1, keepdims=True) + 1e-6)

    sim_ss = xs @ xs.T
    np.fill_diagonal(sim_ss, -1.0)
    d_src = 1.0 - sim_ss.max(axis=1)
    z_drift = (float((1.0 - (xt @ xs.T).max(axis=1)).mean()) - float(d_src.mean())) / float(d_src.std() + 1e-6)
    w_al = float(np.clip((z_drift - 2.5) / 3.0, 0.0, 1.0))
    sh_g = float(np.clip(64.0 / (64.0 + len(xt)), 0.02, 0.40))
    sh_b = float(np.clip(8.0 / (8.0 + len(xt)), 0.04, 0.25))
    xt_cal = (1.0 - w_al) * xt + w_al * (0.65 * _shrinkage_coral(xs, xt, sh_g) + 0.35 * _sensor_block_coral(xs, xt, sh_b))
    xt_cal /= (np.linalg.norm(xt_cal, axis=1, keepdims=True) + 1e-6)
    return xs.astype(np.float32), xt.astype(np.float32), xt_cal.astype(np.float32)


def solve_virtual_pair_drift_map(
    Xt_base: np.ndarray,
    X_twin: np.ndarray,
    weights: np.ndarray,
    lam: float = 0.6,
    renorm: bool = False,
) -> np.ndarray:
    """Closed-form Attention-Weighted Virtual-Pair Drift Operator (Label-Shift-Free Unsupervised DCAE/DS)."""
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


# ---------------------------------------------------------------------------
# Pure Cross-Domain Attention DCAE
# ---------------------------------------------------------------------------

class CrossDomainMemoryAttention(nn.Module):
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

    def forward(self, h_q, h_k, v_mat, key_log_prior=None, mask_self=False):
        Nq, Nk = len(h_q), len(h_k)
        scale = self.log_temp.exp().clamp(2.0, 25.0)
        Q = F.normalize(self.W_q(h_q).view(Nq, self.n_heads, self.d_head), p=2, dim=-1)
        K = F.normalize(self.W_k(h_k).view(Nk, self.n_heads, self.d_head), p=2, dim=-1)
        logits = scale * torch.einsum('qhd,khd->hqk', Q, K)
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
    def __init__(self, d_in: int = 128, d_latent: int = 96, n_heads: int = 4, num_classes: int = 6):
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
        self.cross_attn = CrossDomainMemoryAttention(d_latent, n_heads=n_heads, d_head=max(d_latent // n_heads, 8))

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
    epochs: int = 90,
    use_att: bool = True,
    use_graph: bool = True,
    is_ray: bool = False,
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
    model = DriftAttDCAE(d_in=Xs.shape[1], d_latent=d_lat, n_heads=4, num_classes=K_cls)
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
            if is_ray:
                rec_loo = 2.0 * F.mse_loss(F.normalize(x_loo, dim=-1), xs_t)
            else:
                rec_loo = 0.5 * F.smooth_l1_loss(x_loo, xs_t)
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

                # In-Loop Target Self-Attention Manifold Smoothness (without destructive marginal uniformity!)
                if use_graph and len(xt_sub) > 12:
                    with torch.no_grad():
                        xt_u = F.normalize(xt_sub, dim=-1)
                        sim_in = xt_u @ xt_u.T
                        sim_in.fill_diagonal_(-1e9)
                        _, top_i = torch.topk(sim_in, k=min(8, len(xt_sub) - 1), dim=-1)
                    p_nb = p_t2s[top_i].mean(dim=1).detach()
                    loss_graph = F.kl_div(p_t2s.clamp_min(1e-8).log(), p_nb, reduction='batchmean')
                    loss = loss + ramp * 0.35 * loss_graph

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
            x_twin = (attn_t2s_f @ xs_t).numpy()
            ent_f = -(p_fin * p_fin.clamp_min(1e-8).log()).sum(dim=-1)
            cert_f = ((1.0 - ent_f / math.log(K_cls)).clamp(0.0, 1.0) ** 2).numpy()
        else:
            p_fin = 0.50 * p_lr + 0.50 * p_mlp
            x_twin, cert_f = None, None
    return p_fin.numpy(), x_twin, cert_f


def _worker(args):
    variant, seed, batch, raw_s, ys, raw_t, yt = args

    if variant == 'a1_adabn_wo_att':
        xs, xt = prep_arcsinh_adabn(raw_s, raw_t)
        p, _, _ = fit_dcae_round(xs, ys, xt, seed=seed, use_att=False, use_graph=False, is_ray=False)
        return variant, seed, batch, float(accuracy_score(yt, p.argmax(1)))

    if variant == 'a2_adabn_vstd_r3':
        xs, xt_base = prep_arcsinh_adabn(raw_s, raw_t)
        xt_curr = xt_base.copy()
        for r in range(3):
            p, x_twin, cert = fit_dcae_round(xs, ys, xt_curr, seed=seed + r * 17, use_att=True, use_graph=True, is_ray=False)
            if r < 2:
                xt_curr = solve_virtual_pair_drift_map(xt_base, x_twin, cert, lam=0.8, renorm=False)
        return variant, seed, batch, float(accuracy_score(yt, p.argmax(1)))

    if variant == 'a4_blk_wo_att':
        xs, xt = prep_arcsinh_blk(raw_s, raw_t)
        p, _, _ = fit_dcae_round(xs, ys, xt, seed=seed, use_att=False, use_graph=False, is_ray=False)
        return variant, seed, batch, float(accuracy_score(yt, p.argmax(1)))

    if variant == 'a3_blk_vstd_r3':
        xs, xt_base = prep_arcsinh_adabn(raw_s, raw_t)
        _, xt_curr = prep_arcsinh_blk(raw_s, raw_t)
        for r in range(3):
            p, x_twin, cert = fit_dcae_round(xs, ys, xt_curr, seed=seed + r * 17, use_att=True, use_graph=True, is_ray=False)
            if r < 2:
                xt_curr = solve_virtual_pair_drift_map(xt_base, x_twin, cert, lam=0.8, renorm=False)
        return variant, seed, batch, float(accuracy_score(yt, p.argmax(1)))

    if variant == 'a5_dual_cocal_r3':
        # Co-Calibrated Dual-View Virtual-Standard CD-AttDCAE:
        # View A (arcsinh amplitude + sensor block) & View B (Clifford-Tuma directional ray)
        # jointly refine virtual transfer standards across 3 rounds!
        xs_a, xt_a_base = prep_arcsinh_adabn(raw_s, raw_t)
        _, xt_a_curr = prep_arcsinh_blk(raw_s, raw_t)
        xs_r, xt_r_base, xt_r_curr = prep_ray_zgate(raw_s, raw_t)
        K_cls = int(ys.max()) + 1

        for r in range(3):
            pa, x_twin_a, cert_a = fit_dcae_round(xs_a, ys, xt_a_curr, seed=seed + r * 17, use_att=True, use_graph=True, is_ray=False)
            pr, x_twin_r, cert_r = fit_dcae_round(xs_r, ys, xt_r_curr, seed=seed + r * 17 + 5, use_att=True, use_graph=True, is_ray=True)
            p_joint = 0.55 * pa + 0.45 * pr
            if r < 2:
                # Joint confidence: agreement between amplitude view & directional view!
                ent_j = -(p_joint * np.log(np.clip(p_joint, 1e-8, 1.0))).sum(axis=-1)
                cert_j = (np.clip(1.0 - ent_j / math.log(K_cls), 0.0, 1.0)) ** 2
                agree_views = (pa.argmax(1) == pr.argmax(1)).astype(np.float64)
                w_co = cert_j * (0.25 + 0.75 * agree_views)
                # Re-solve BOTH views' drift maps using co-calibrated confidence weights!
                xt_a_curr = solve_virtual_pair_drift_map(xt_a_base, x_twin_a, w_co, lam=0.8, renorm=False)
                xt_r_curr = solve_virtual_pair_drift_map(xt_r_base, x_twin_r, w_co, lam=0.4, renorm=True)
        return variant, seed, batch, float(accuracy_score(yt, p_joint.argmax(1)))

    raise ValueError(variant)


if __name__ == '__main__':
    mat = sio.loadmat(ROOT / 'data/UciData.mat')
    raw = list(mat['data'][0])
    labels = [a.ravel().astype(np.int64) - 1 for a in mat['label'][0]]

    variants = ('a1_adabn_wo_att', 'a2_adabn_vstd_r3', 'a4_blk_wo_att', 'a3_blk_vstd_r3', 'a5_dual_cocal_r3')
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
        print(f"[{v:18s}] Mean = {np.mean(sm):.4%} ± {np.std(sm, ddof=1):.4%} | B2..10={bl}", flush=True)
    print(f"Paired t-test a2_adabn_vstd_r3 vs a1_adabn_wo_att: p = {stats.ttest_rel(means['a2_adabn_vstd_r3'], means['a1_adabn_wo_att']).pvalue:.6f}")
    print(f"Paired t-test a3_blk_vstd_r3   vs a4_blk_wo_att:   p = {stats.ttest_rel(means['a3_blk_vstd_r3'], means['a4_blk_wo_att']).pvalue:.6f}")
    print(f"Paired t-test a5_dual_cocal_r3 vs a4_blk_wo_att:   p = {stats.ttest_rel(means['a5_dual_cocal_r3'], means['a4_blk_wo_att']).pvalue:.6f}")
