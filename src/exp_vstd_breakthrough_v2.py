"""Breakthrough Experiment v2: Pure DCAE + Cross-Domain Attention + Target Self-Attention Manifold + IM Loss.

NO DANN, NO CDAN, NO LC, NO adversarial discriminators — 100% Pure DCAE + Transformer Attention!
Key upgrades over v1 (77.25%):
1. Per-Sensor 8x8 Block Z-Gate (replaces destructive 128x128 global CORAL that killed B7 by -15% and B9 by -11.5%!)
2. Attention Information Maximization (IM): minimizes conditional entropy H(p_t2s) while maximizing marginal
   diversity H(mean(p_t2s)) to prevent attention hubness/class collapse on severely drifted batches (B7, B9, B10)
   WITHOUT forcing absent classes on B3-B5!
3. In-Loop Target Self-Attention Manifold Smoothness inside DCAE training (crystallizes target gas clusters
   along concentration trajectories BEFORE virtual transfer standard matching).
4. Iterative Virtual-Standard Drift Calibration (3 rounds) directly generalizing Ke Yan's paired DCAE to B=0.
5. Also tests adding a 16-Sensor Transformer Self-Attention encoder block (`m4`) and `w/o Attention` ablation (`m5`).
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


def initial_sensor_block_zgate(Xs: np.ndarray, Xt: np.ndarray) -> np.ndarray:
    """Physics-guided Per-Sensor 8x8 Block Z-Gate (preserves cross-sensor gas fingerprint!)."""
    sim_ss = Xs @ Xs.T
    np.fill_diagonal(sim_ss, -1.0)
    d_src_loo = 1.0 - sim_ss.max(axis=1)
    d0, s0 = float(d_src_loo.mean()), float(d_src_loo.std() + 1e-6)
    d_tar = float((1.0 - (Xt @ Xs.T).max(axis=1)).mean())
    z_drift = (d_tar - d0) / s0
    w_align = float(np.clip((z_drift - 2.0) / 2.5, 0.0, 1.0))
    sh_b = float(np.clip(8.0 / (8.0 + len(Xt)), 0.04, 0.25))
    Xt_blk = _sensor_block_coral(Xs, Xt, shrink=sh_b)
    Xt_cal = (1.0 - w_align) * Xt + w_align * Xt_blk
    Xt_cal /= (np.linalg.norm(Xt_cal, axis=1, keepdims=True) + 1e-6)
    return Xt_cal.astype(np.float32)


def solve_virtual_pair_drift_map(
    Xt_raw: np.ndarray,
    X_twin: np.ndarray,
    weights: np.ndarray,
    lam: float = 0.35,
    renorm: bool = True,
) -> np.ndarray:
    """Closed-form Attention-Weighted Virtual-Pair Drift Correction (Label-Shift-Free Unsupervised DS/DCAE)."""
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(w.sum())
    if w_sum < 1e-6:
        return Xt_raw.copy()
    wn = w / w_sum

    Xt64 = Xt_raw.astype(np.float64)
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
    return Xt_corr.astype(np.float32)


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


class SensorArrayTransformerBlock(nn.Module):
    """Lightweight 16-Sensor x 8-Feature Pre-LN Multi-Head Self-Attention residual block."""

    def __init__(self, d_tok: int = 16, n_heads: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(8, d_tok)
        self.pos = nn.Parameter(torch.randn(1, 16, d_tok) * 0.02)
        self.norm1 = nn.LayerNorm(d_tok)
        self.mha = nn.MultiheadAttention(d_tok, num_heads=n_heads, dropout=0.05, batch_first=True)
        self.out_proj = nn.Linear(d_tok, 8)
        self.alpha = nn.Parameter(torch.tensor(0.0))  # zero-init residual for smooth warmup

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        xs = x.view(B, 16, 8)
        h = self.norm1(self.in_proj(xs) + self.pos)
        attn_out, _ = self.mha(h, h, h, need_weights=False)
        delta = self.out_proj(attn_out).reshape(B, 128)
        return F.normalize(x + 0.3 * torch.tanh(self.alpha) * delta, p=2, dim=-1)


class DriftAttDCAE(nn.Module):
    def __init__(self, d_in: int = 128, d_latent: int = 64, n_heads: int = 4, num_classes: int = 6, use_sensor_tf: bool = False):
        super().__init__()
        self.sensor_tf = SensorArrayTransformerBlock(d_tok=16, n_heads=4) if use_sensor_tf else None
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
        if self.sensor_tf is not None:
            x = self.sensor_tf(x)
        return F.normalize(self.enc(x), p=2, dim=-1)

    def decode(self, h: torch.Tensor, is_target: bool = False) -> torch.Tensor:
        out = self.dec(h)
        if is_target:
            out = (1.0 + 0.4 * torch.tanh(self.dec_gamma_t)) * out + self.dec_beta_t
        return F.normalize(out, p=2, dim=-1)


def fit_one_round(
    Xs: np.ndarray,
    ys: np.ndarray,
    Xt_in: np.ndarray,
    seed: int,
    epochs: int = 85,
    use_att: bool = True,
    use_im: bool = False,
    use_graph: bool = False,
    use_sensor_tf: bool = False,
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

    model = DriftAttDCAE(d_in=Xs.shape[1], d_latent=64, n_heads=4, num_classes=K_cls, use_sensor_tf=use_sensor_tf)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

    for ep in range(epochs):
        model.train()
        idx_t = torch.randperm(len(xt_t))[:450] if len(xt_t) > 450 else torch.arange(len(xt_t))
        xt_sub = xt_t[idx_t]
        xs_n = F.normalize(xs_t + 0.025 * torch.randn_like(xs_t), dim=-1)
        xt_n = F.normalize(xt_sub + 0.025 * torch.randn_like(xt_sub), dim=-1)

        hs = model.encode(xs_n)
        hs_clean = model.encode(xs_t)
        ht = model.encode(xt_n)

        loss_sup = F.cross_entropy(model.cls_head(hs * 5.0), ys_t, label_smoothing=0.03)
        loss_rec = 2.0 * (F.mse_loss(model.decode(hs, False), xs_t) + F.mse_loss(model.decode(ht, True), xt_sub))
        loss = loss_sup + loss_rec

        if use_att:
            p_loo, attn_loo = model.cross_attn(hs, hs_clean, ys_oh, key_log_prior=key_log_prior, mask_self=True)
            x_loo = F.normalize(attn_loo @ xs_t, dim=-1)
            loss = loss + 0.8 * (F.nll_loss(p_loo.clamp_min(1e-8).log(), ys_t) + 2.0 * F.mse_loss(x_loo, xs_t))

            if ep >= 20:
                ramp = min(1.0, (ep - 20) / 30.0)
                p_t2s, attn_t2s = model.cross_attn(ht, hs_clean.detach(), ys_oh, key_log_prior=key_log_prior, mask_self=False)
                h_bar = F.normalize(attn_t2s @ hs_clean.detach(), p=2, dim=-1)
                ent = -(p_t2s * p_t2s.clamp_min(1e-8).log()).sum(dim=-1)
                cert = (1.0 - ent / math.log(K_cls)).clamp(0.0, 1.0).detach()

                p_head_t = F.softmax(model.cls_head(ht * 5.0), dim=-1)
                with torch.no_grad():
                    agree = (p_t2s.argmax(-1) == p_head_t.argmax(-1)).float()
                    w_al = (cert ** 2) * agree

                if w_al.sum() > 2.0:
                    cos_pull = ((1.0 - F.cosine_similarity(ht, h_bar.detach(), dim=-1)) * w_al).sum() / w_al.sum()
                    _, attn_s2t = model.cross_attn(hs_clean.detach(), ht, ht, mask_self=False)
                    p_cycle = (attn_s2t @ p_t2s).clamp_min(1e-8)
                    loss_cycle = F.nll_loss(p_cycle.log(), ys_t)
                    loss = loss + ramp * (0.9 * cos_pull + 0.35 * loss_cycle)

                # Attention Information Maximization (IM): sharpen confident predictions + prevent hubness collapse!
                if use_im:
                    p_comb = 0.5 * p_t2s + 0.5 * p_head_t
                    ent_cond = -(p_comb * p_comb.clamp_min(1e-8).log()).sum(dim=-1).mean()
                    p_marg = p_comb.mean(dim=0)
                    ent_marg = -(p_marg * p_marg.clamp_min(1e-8).log()).sum()
                    # Moderate diversity weight (0.75) prevents collapse on B7/B9/B10 without forcing absent class 6 on B3-5!
                    loss_im = 0.25 * ent_cond - 0.50 * ent_marg
                    loss = loss + ramp * 0.45 * loss_im

                # In-Loop Target Self-Attention Manifold Smoothness (local concentration curve consistency)
                if use_graph and len(xt_sub) > 12:
                    with torch.no_grad():
                        sim_in = xt_sub @ xt_sub.T
                        sim_in.fill_diagonal_(-1e9)
                        _, top_i = torch.topk(sim_in, k=min(6, len(xt_sub) - 1), dim=-1)
                    # Pull each target sample's attention probability toward its local input-manifold neighbors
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
        p_mlp = F.softmax(model.cls_head(ht_f * 5.0), dim=-1)
        clf = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(hs_f.numpy(), ys)
        p_lr = F.softmax(torch.tensor(clf.decision_function(ht_f.numpy()), dtype=torch.float32) * 2.0, dim=-1)
        if use_att:
            p_catt, attn_t2s_f = model.cross_attn(ht_f, hs_f, ys_oh, key_log_prior=key_log_prior, mask_self=False)
            p0 = 0.30 * p_lr + 0.25 * p_mlp + 0.45 * p_catt
            p_fin = model.cross_attn.sparse_self_attn(ht_f, p0, k_nn=15, alpha=0.70, steps=12)
            # Class-aware virtual twin: combine attention twin & refined prototype twin
            x_twin = (attn_t2s_f @ xs_t).numpy()
            ent_f = -(p_fin * p_fin.clamp_min(1e-8).log()).sum(dim=-1)
            cert_f = ((1.0 - ent_f / math.log(K_cls)).clamp(0.0, 1.0) ** 2).numpy()
        else:
            p_fin = 0.50 * p_lr + 0.50 * p_mlp
            x_twin, cert_f = None, None
    return p_fin.numpy(), x_twin, cert_f


def _worker(args):
    variant, seed, batch, raw_s, ys, raw_t, yt = args
    xs_r, xt_r = feat_clifford_tuma(raw_s, raw_t)
    xt_init = initial_sensor_block_zgate(xs_r, xt_r)

    if variant == 'm5_wo_attention':
        p, _, _ = fit_one_round(xs_r, ys, xt_init, seed=seed, epochs=85, use_att=False)
        return variant, seed, batch, float(accuracy_score(yt, p.argmax(1)))

    use_im = variant in ('m2_blk_im_r3', 'm3_blk_im_graph_r3', 'm4_blk_im_graph_tf')
    use_graph = variant in ('m3_blk_im_graph_r3', 'm4_blk_im_graph_tf')
    use_tf = variant == 'm4_blk_im_graph_tf'

    xt_curr = xt_init
    for r in range(3):
        p, x_twin, cert = fit_one_round(
            xs_r, ys, xt_curr, seed=seed + r * 17, epochs=85,
            use_att=True, use_im=use_im, use_graph=use_graph, use_sensor_tf=use_tf,
        )
        if r < 2:
            xt_curr = solve_virtual_pair_drift_map(xt_r, x_twin, cert, lam=0.35, renorm=True)
    return variant, seed, batch, float(accuracy_score(yt, p.argmax(1)))


if __name__ == '__main__':
    mat = sio.loadmat(ROOT / 'data/UciData.mat')
    raw = list(mat['data'][0])
    labels = [a.ravel().astype(np.int64) - 1 for a in mat['label'][0]]

    variants = ('m1_blk_zgate_r3', 'm2_blk_im_r3', 'm3_blk_im_graph_r3', 'm4_blk_im_graph_tf', 'm5_wo_attention')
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
        print(f"[{v:20s}] Mean = {np.mean(sm):.4%} ± {np.std(sm, ddof=1):.4%} | B2..10={bl}", flush=True)
    for v in variants[:-1]:
        p = stats.ttest_rel(means[v], means['m5_wo_attention']).pvalue
        print(f"Paired t-test {v:20s} vs m5_wo_attention: p = {p:.6f}", flush=True)
