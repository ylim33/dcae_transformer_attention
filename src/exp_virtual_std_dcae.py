"""Experiment: Iterative Virtual-Standard Self-Calibrating CD-AttDCAE (100% Pure DCAE + Attention, NO DANN/CDAN/LC!).

Core Idea (Direct Deepening of Ke Yan's DCAE 2016):
- Original DCAE needs B physical paired transfer standards {(x_s^b, x_t^b)} to learn drift compensation.
- Our Iterative Cross-Domain Attention DCAE discovers VIRTUAL paired transfer standards {(x_t^i, x_bar_s^i, w_i)}
  via Bidirectional Multi-Head Cross-Domain Memory Attention + Target Manifold Self-Attention.
- Solving the attention-weighted ridge drift operator:
      min_{W, b} sum_i w_i || x_t^i W + b - x_bar_s^i ||^2 + lam || W - I ||_F^2
  gives a LABEL-SHIFT-FREE drift correction (unlike blind CORAL which hurts skewed Batches 6 & 7!).
- When B > 0 (semi-supervised), real physical standards simply join the same virtual-pair operator with high weight!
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
# Feature representations (100% leakage-free)
# ---------------------------------------------------------------------------

def feat_clifford_tuma(raw_s: np.ndarray, raw_t: np.ndarray):
    ls = np.sign(raw_s) * np.log1p(np.abs(raw_s))
    lt = np.sign(raw_t) * np.log1p(np.abs(raw_t))
    mu = ls.mean(axis=0, keepdims=True)
    sd = ls.std(axis=0, keepdims=True) + 1e-6
    zs = (ls - mu) / sd
    zt = (lt - mu) / sd
    xs = zs / (np.linalg.norm(zs, axis=1, keepdims=True) + 1e-6)
    xt = zt / (np.linalg.norm(zt, axis=1, keepdims=True) + 1e-6)
    return xs.astype(np.float32), xt.astype(np.float32)


def feat_arcsinh_z(raw_s: np.ndarray, raw_t: np.ndarray):
    """arcsinh compressed features standardized by source stats (amplitude-preserving)."""
    as_s = np.arcsinh(raw_s)
    as_t = np.arcsinh(raw_t)
    mu = as_s.mean(axis=0, keepdims=True)
    sd = as_s.std(axis=0, keepdims=True) + 1e-6
    xs = np.clip((as_s - mu) / sd, -12.0, 12.0).astype(np.float32)
    xt = np.clip((as_t - mu) / sd, -12.0, 12.0).astype(np.float32)
    return xs, xt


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


def initial_zgate_ray(Xs: np.ndarray, Xt: np.ndarray) -> np.ndarray:
    sim_ss = Xs @ Xs.T
    np.fill_diagonal(sim_ss, -1.0)
    d_src_loo = 1.0 - sim_ss.max(axis=1)
    d0, s0 = float(d_src_loo.mean()), float(d_src_loo.std() + 1e-6)
    d_tar = float((1.0 - (Xt @ Xs.T).max(axis=1)).mean())
    z_drift = (d_tar - d0) / s0
    w_align = float(np.clip((z_drift - 2.5) / 3.0, 0.0, 1.0))
    sh_g = float(np.clip(64.0 / (64.0 + len(Xt)), 0.02, 0.40))
    sh_b = float(np.clip(8.0 / (8.0 + len(Xt)), 0.04, 0.25))
    Xt_glob = _shrinkage_coral(Xs, Xt, shrink=sh_g)
    Xt_blk = _sensor_block_coral(Xs, Xt, shrink=sh_b)
    Xt_cal = (1.0 - w_align) * Xt + w_align * (0.65 * Xt_glob + 0.35 * Xt_blk)
    Xt_cal /= (np.linalg.norm(Xt_cal, axis=1, keepdims=True) + 1e-6)
    return Xt_cal.astype(np.float32)


def solve_virtual_pair_drift_map(
    Xt_raw: np.ndarray,
    X_twin: np.ndarray,
    weights: np.ndarray,
    lam: float = 0.5,
    renorm: bool = True,
) -> np.ndarray:
    """Closed-form Attention-Weighted Virtual-Pair Drift Correction (Label-Shift-Free Unsupervised DS/DCAE!).

    Solves: min_{W, b} sum_i w_i || x_t^i W + b - x_twin^i ||^2 + lam || W - I ||_F^2
    Note: Centering around weighted means decouples b from W cleanly!
    """
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(w.sum())
    if w_sum < 1e-6:
        return Xt_raw.copy()
    wn = w / w_sum  # sums to 1

    Xt64 = Xt_raw.astype(np.float64)
    Xs64 = X_twin.astype(np.float64)
    mu_t = (wn[:, None] * Xt64).sum(axis=0, keepdims=True)
    mu_s = (wn[:, None] * Xs64).sum(axis=0, keepdims=True)

    Xt_c = Xt64 - mu_t
    Xs_c = Xs64 - mu_s
    d = Xt64.shape[1]

    # Weighted covariance and cross-covariance
    # Scale lam relative to trace(C_tt)/d so regularization is scale-invariant!
    C_tt = (Xt_c.T * wn) @ Xt_c
    C_ts = (Xt_c.T * wn) @ Xs_c
    reg = lam * max(float(np.trace(C_tt)) / d, 1e-6)
    W = la.solve(C_tt + reg * np.eye(d), C_ts + reg * np.eye(d), assume_a='pos')

    Xt_corr = (Xt64 - mu_t) @ W + mu_s
    if renorm:
        Xt_corr = Xt_corr / (np.linalg.norm(Xt_corr, axis=1, keepdims=True) + 1e-6)
    return Xt_corr.astype(np.float32)


# ---------------------------------------------------------------------------
# Pure Cross-Domain Attention DCAE Model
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
    def __init__(self, d_in: int = 128, d_latent: int = 64, n_heads: int = 4, num_classes: int = 6):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(d_in, d_latent),
            nn.LayerNorm(d_latent),
            nn.GELU(),
            nn.Linear(d_latent, d_latent),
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


def fit_one_round(
    Xs: np.ndarray,
    ys: np.ndarray,
    Xt_in: np.ndarray,
    seed: int,
    epochs: int = 90,
    use_att: bool = True,
    use_bal: bool = True,
    renorm_rec: bool = True,
    noise_std: float = 0.025,
    prev_pseudo_p: np.ndarray | None = None,
    prev_cert: np.ndarray | None = None,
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
    key_log_prior = torch.log(inv_f / inv_f.mean()) if use_bal else None

    model = DriftAttDCAE(d_in=Xs.shape[1], d_latent=64, n_heads=4, num_classes=K_cls)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

    for ep in range(epochs):
        model.train()
        idx_t = torch.randperm(len(xt_t))[:450] if len(xt_t) > 450 else torch.arange(len(xt_t))
        xt_sub = xt_t[idx_t]
        xs_n = xs_t + noise_std * torch.randn_like(xs_t)
        xt_n = xt_sub + noise_std * torch.randn_like(xt_sub)
        if renorm_rec:
            xs_n = F.normalize(xs_n, dim=-1)
            xt_n = F.normalize(xt_n, dim=-1)

        hs = model.encode(xs_n)
        hs_clean = model.encode(xs_t)
        ht = model.encode(xt_n)

        loss_sup = F.cross_entropy(model.cls_head(hs * 5.0), ys_t, label_smoothing=0.03)
        rs = model.decode(hs, is_target=False)
        rt = model.decode(ht, is_target=True)
        if renorm_rec:
            rs = F.normalize(rs, dim=-1)
            rt = F.normalize(rt, dim=-1)
            loss_rec = 2.0 * (F.mse_loss(rs, xs_t) + F.mse_loss(rt, xt_sub))
        else:
            loss_rec = 1.0 * (F.smooth_l1_loss(rs, xs_t) + F.smooth_l1_loss(rt, xt_sub))
        loss = loss_sup + loss_rec

        if use_att:
            p_loo, attn_loo = model.cross_attn(hs, hs_clean, ys_oh, key_log_prior=key_log_prior, mask_self=True)
            x_loo = attn_loo @ xs_t
            if renorm_rec:
                x_loo = F.normalize(x_loo, dim=-1)
                rec_loo = 2.0 * F.mse_loss(x_loo, xs_t)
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
                    p_head_t = F.softmax(model.cls_head(ht * 5.0), dim=-1)
                    agree = (p_t2s.argmax(-1) == p_head_t.argmax(-1)).float()
                    w_al = (cert ** 2) * agree
                if w_al.sum() > 2.0:
                    cos_pull = ((1.0 - F.cosine_similarity(ht, h_bar.detach(), dim=-1)) * w_al).sum() / w_al.sum()
                    _, attn_s2t = model.cross_attn(hs_clean.detach(), ht, ht, mask_self=False)
                    p_cycle = (attn_s2t @ p_t2s).clamp_min(1e-8)
                    loss_cycle = F.nll_loss(p_cycle.log(), ys_t)
                    loss = loss + ramp * (0.9 * cos_pull + 0.35 * loss_cycle)

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.inference_mode():
        hs_f = model.encode(xs_t)
        ht_f = model.encode(xt_t)
        p_mlp = F.softmax(model.cls_head(ht_f * 5.0), dim=-1)
        clf = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(hs_f.numpy(), ys)
        p_lr = F.softmax(torch.tensor(clf.decision_function(ht_f.numpy()), dtype=torch.float32) * 2.0, dim=-1)
        if use_att:
            p_catt, attn_t2s_f = model.cross_attn(ht_f, hs_f, ys_oh, key_log_prior=key_log_prior, mask_self=False)
            p0 = 0.30 * p_lr + 0.25 * p_mlp + 0.45 * p_catt
            p_fin = model.cross_attn.sparse_self_attn(ht_f, p0, k_nn=15, alpha=0.70, steps=12)
            # Virtual paired source twin in RAW input space!
            # Use class-filtered or full attention twin:
            x_twin = (attn_t2s_f @ xs_t).numpy()
            # Confidence = agreement * (1 - norm_entropy)^2
            ent_f = -(p_fin * p_fin.clamp_min(1e-8).log()).sum(dim=-1)
            cert_f = ((1.0 - ent_f / math.log(K_cls)).clamp(0.0, 1.0) ** 2).numpy()
        else:
            p_fin = 0.50 * p_lr + 0.50 * p_mlp
            x_twin = None
            cert_f = None
    return p_fin.numpy(), x_twin, cert_f


def _worker(args):
    variant, seed, batch, raw_s, ys, raw_t, yt = args
    xs_r, xt_r = feat_clifford_tuma(raw_s, raw_t)
    xs_a, xt_a = feat_arcsinh_z(raw_s, raw_t)

    if variant == 'r1_base_zgate':
        # Single round baseline with drift-conditioned decoder + class-balanced attention
        xt_init = initial_zgate_ray(xs_r, xt_r)
        p1, _, _ = fit_one_round(xs_r, ys, xt_init, seed=seed, use_att=True, use_bal=True, renorm_rec=True)
        return variant, seed, batch, float(accuracy_score(yt, p1.argmax(1)))

    if variant in ('r2_vstd_from_raw', 'r3_vstd_from_raw'):
        # NO BLIND CORAL AT ALL! Round 1 starts from raw Clifford-Tuma rays,
        # then Round 2 & 3 solve Label-Shift-Free Virtual-Pair Drift Map from raw xt_r -> x_twin!
        n_rounds = 2 if variant == 'r2_vstd_from_raw' else 3
        xt_curr = xt_r.copy()
        for r in range(n_rounds):
            p, x_twin, cert = fit_one_round(xs_r, ys, xt_curr, seed=seed + r * 17, epochs=85, use_att=True, use_bal=True, renorm_rec=True)
            if r < n_rounds - 1:
                xt_curr = solve_virtual_pair_drift_map(xt_r, x_twin, cert, lam=0.4, renorm=True)
        return variant, seed, batch, float(accuracy_score(yt, p.argmax(1)))

    if variant in ('r2_vstd_from_zgate', 'r3_vstd_from_zgate'):
        # Round 1 uses z-gate init ONLY to bootstrap initial attention pairs,
        # then Round 2 & 3 remap directly from RAW xt_r -> x_twin (discarding any blind CORAL label-shift bias!)
        n_rounds = 2 if variant == 'r2_vstd_from_zgate' else 3
        xt_curr = initial_zgate_ray(xs_r, xt_r)
        for r in range(n_rounds):
            p, x_twin, cert = fit_one_round(xs_r, ys, xt_curr, seed=seed + r * 17, epochs=85, use_att=True, use_bal=True, renorm_rec=True)
            if r < n_rounds - 1:
                xt_curr = solve_virtual_pair_drift_map(xt_r, x_twin, cert, lam=0.4, renorm=True)
        return variant, seed, batch, float(accuracy_score(yt, p.argmax(1)))

    if variant == 'r3_vstd_arcsinh_fuse':
        # Dual-Scale Iterative Virtual-Standard DCAE:
        # 1) Bootstrap Attention Virtual Pairs on Ray view (drift-robust direction)
        # 2) Solve Virtual-Pair Drift Map BOTH in Ray space AND in arcsinh amplitude space!
        # 3) Run DriftAttDCAE on calibrated arcsinh space + calibrated ray space and fuse!
        xt_curr_r = initial_zgate_ray(xs_r, xt_r)
        for r in range(2):
            p_r, x_twin_r, cert = fit_one_round(xs_r, ys, xt_curr_r, seed=seed + r * 17, epochs=85, use_att=True, use_bal=True, renorm_rec=True)
            xt_curr_r = solve_virtual_pair_drift_map(xt_r, x_twin_r, cert, lam=0.4, renorm=True)
        p_r_fin, _, cert_fin = fit_one_round(xs_r, ys, xt_curr_r, seed=seed + 34, epochs=85, use_att=True, use_bal=True, renorm_rec=True)

        # Now build arcsinh virtual twins using the converged attention probabilities!
        # Wait: even better, compute class-prototype twins in arcsinh space weighted by p_r_fin!
        K_cls = int(ys.max()) + 1
        src_proto_a = np.stack([xs_a[ys == c].mean(axis=0) for c in range(K_cls)], axis=0)  # (K, 128)
        x_twin_a = p_r_fin @ src_proto_a  # (Nt, 128)
        xt_cal_a = solve_virtual_pair_drift_map(xt_a, x_twin_a, cert_fin, lam=0.8, renorm=False)
        p_a_fin, _, _ = fit_one_round(xs_a, ys, xt_cal_a, seed=seed + 51, epochs=85, use_att=True, use_bal=True, renorm_rec=False, noise_std=0.06)

        p_fuse = 0.5 * p_r_fin + 0.5 * p_a_fin
        return variant, seed, batch, float(accuracy_score(yt, p_fuse.argmax(1)))

    raise ValueError(variant)


if __name__ == '__main__':
    mat = sio.loadmat(ROOT / 'data/UciData.mat')
    raw = list(mat['data'][0])
    labels = [a.ravel().astype(np.int64) - 1 for a in mat['label'][0]]

    variants = (
        'r1_base_zgate',
        'r2_vstd_from_raw',
        'r3_vstd_from_raw',
        'r2_vstd_from_zgate',
        'r3_vstd_from_zgate',
        'r3_vstd_arcsinh_fuse',
    )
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
    for v in variants[1:]:
        p = stats.ttest_rel(means[v], means['r1_base_zgate']).pvalue
        print(f"Paired t-test {v:22s} vs r1_base_zgate: p = {p:.6f}", flush=True)
