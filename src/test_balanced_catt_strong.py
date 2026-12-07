"""Test Class-Balanced Multi-Head Cross-Domain Attention + Target Self-Attention on AE-CDANLC (5 seeds)."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys
import numpy as np
import scipy.io as sio
from scipy import stats
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score

BACHELOR_DIR = Path(r'.\repos\ylim33_bachelor_da\ylim33-bachelor_thesis_domain_adaptation-bed6446\uci_training\dann_cdan_lc')
sys.path.insert(0, str(BACHELOR_DIR))

from loaddataset import preprocess
from model import GradientReversal, project_domain, set_seed
from params import Config
from train import latent_center_loss
from utils import Stratified, continuous_target, make_loaders
from test_decoupled_opt_att import AECDANBackbone

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2, 3, 4]


class BalancedCrossDomainAttention(nn.Module):
    """Class-Balanced Multi-Head Cross-Domain Attention + Sparse Target Self-Attention."""

    def __init__(self, d_in: int, n_heads: int = 4, d_head: int = 32, init_temp: float = 12.0):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_head
        self.W_q = nn.Linear(d_in, n_heads * d_head, bias=False)
        self.W_k = nn.Linear(d_in, n_heads * d_head, bias=False)
        nn.init.orthogonal_(self.W_q.weight)
        with torch.no_grad():
            self.W_k.weight.copy_(self.W_q.weight)
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp)))

    def forward(
        self, h_q: torch.Tensor, h_k: torch.Tensor, y_k: torch.Tensor, num_classes: int = 6, mask_self: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        Nq, Nk = len(h_q), len(h_k)
        scale = self.log_temp.exp().clamp(2.0, 25.0)
        Q = F.normalize(self.W_q(h_q).view(Nq, self.n_heads, self.d_head), p=2, dim=-1)
        K = F.normalize(self.W_k(h_k).view(Nk, self.n_heads, self.d_head), p=2, dim=-1)
        logits = scale * torch.einsum('qhd,khd->hqk', Q, K)  # (H, Nq, Nk)
        # Class-balanced log-prior correction so rare source classes (e.g. Gas 4 with 30 samples) get equal attention mass!
        counts = torch.bincount(y_k, minlength=num_classes).float().clamp_min(1.0)
        log_key_weight = -torch.log(counts[y_k])  # (Nk,)
        logits = logits + log_key_weight.view(1, 1, Nk)
        if mask_self and Nq == Nk:
            eye = torch.eye(Nq, dtype=torch.bool, device=h_q.device).unsqueeze(0)
            logits = logits.masked_fill(eye, -1e9)
        attn = F.softmax(logits, dim=-1).mean(dim=0)  # (Nq, Nk)
        y_oh = F.one_hot(y_k, num_classes=num_classes).float()
        probs = (attn @ y_oh).clamp_min(1e-8)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        return probs, attn

    def sparse_target_self_attention(
        self, h_t: torch.Tensor, init_probs: torch.Tensor, k_nn: int = 12, alpha: float = 0.55, steps: int = 8
    ) -> torch.Tensor:
        Nt = len(h_t)
        if Nt <= 4:
            return init_probs
        Q = F.normalize(self.W_q(h_t).view(Nt, self.n_heads, self.d_head), p=2, dim=-1)
        K = F.normalize(self.W_k(h_t).view(Nt, self.n_heads, self.d_head), p=2, dim=-1)
        sim = torch.einsum('qhd,khd->hqk', Q, K).mean(dim=0)
        sim.fill_diagonal_(-1e9)
        k = min(k_nn, Nt - 1)
        top_v, top_i = torch.topk(sim, k=k, dim=-1)
        W = torch.zeros_like(sim)
        W.scatter_(1, top_i, F.softmax(top_v * 10.0, dim=-1))
        W = 0.5 * (W + W.T)
        deg_inv = 1.0 / W.sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        S = deg_inv * W * deg_inv.T
        P = init_probs
        for _ in range(steps):
            P = alpha * (S @ P) + (1.0 - alpha) * init_probs
            P = P / P.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return P


def _worker(args):
    seed, batch, raw_s, ys, raw_t, yt = args
    cfg = Config()
    xs_all, xt_all = preprocess(raw_s, [raw_s, raw_t])
    ys_all = torch.from_numpy(ys.astype(np.int64))

    # Stage 1: Drift-Conditioned AE-CDANLC backbone (native SGD)
    set_seed(seed)
    backbone = AECDANBackbone(cfg)
    set_seed(seed)
    for layer in backbone.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
    project_domain(backbone, cfg.spectral_cap)
    torch.manual_seed(seed + 10000)

    opt_sgd = torch.optim.SGD(backbone.parameters(), lr=cfg.learning_rate, momentum=cfg.momentum, weight_decay=1e-4)
    sched_sgd = torch.optim.lr_scheduler.CosineAnnealingLR(opt_sgd, T_max=cfg.epochs, eta_min=cfg.eta_min)
    _, target_loader = make_loaders(xs_all, ys_all, xt_all, cfg, seed)
    stratified = Stratified(ys_all.numpy(), cfg.batch_size, seed + 11000)
    persistent_target = continuous_target(target_loader)

    for epoch in range(cfg.epochs):
        backbone.train()
        for step in range(cfg.steps_per_epoch):
            indices = stratified.take()
            xs, ys_b = xs_all[indices], ys_all[indices]
            (xt,) = next(persistent_target)
            ramp = cfg.epochs * cfg.steps_per_epoch
            progress = min(epoch * cfg.steps_per_epoch + step, ramp - 1) / (ramp - 1)
            coeff = float(2.0 / (1.0 + np.exp(-cfg.gamma * progress)) - 1.0)

            feats = backbone.extractor(torch.cat([xs, xt], dim=0))
            fs, ft = feats.split([len(xs), len(xt)])
            ls, lt = backbone.classifier(fs), backbone.classifier(ft)

            loss_cls = F.cross_entropy(ls, ys_b)
            ps, pt = F.softmax(ls, dim=1).detach(), F.softmax(lt, dim=1).detach()
            dom_s = (fs.unsqueeze(2) * ps.unsqueeze(1)).reshape(len(xs), -1)
            dom_t = (ft.unsqueeze(2) * pt.unsqueeze(1)).reshape(len(xt), -1)
            dl_s = backbone.domain(GradientReversal.apply(dom_s, coeff)).squeeze(1)
            dl_t = backbone.domain(GradientReversal.apply(dom_t, coeff)).squeeze(1)

            ent_s = -(ps * ps.clamp_min(1e-8).log()).sum(dim=1)
            ent_t = -(pt * pt.clamp_min(1e-8).log()).sum(dim=1)
            w_s = (1.0 + torch.exp(-ent_s)); w_s = w_s / w_s.mean()
            w_t = (1.0 + torch.exp(-ent_t)); w_t = w_t / w_t.mean()

            loss_dom = 0.5 * (
                (F.binary_cross_entropy_with_logits(dl_s, torch.ones_like(dl_s), reduction='none') * w_s).mean() +
                (F.binary_cross_entropy_with_logits(dl_t, torch.zeros_like(dl_t), reduction='none') * w_t).mean()
            )
            loss_lc = latent_center_loss(fs, ys_b, ft, lt, cfg.classes, cfg.epsilon)
            rec_s = backbone.decoder(fs)
            rec_t = (1.0 + 0.5 * torch.tanh(backbone.target_drift_gamma)) * backbone.decoder(ft) + backbone.target_drift_beta
            loss_ae = 0.5 * (F.smooth_l1_loss(rec_s, xs) + F.smooth_l1_loss(rec_t, xt))

            loss = loss_cls + cfg.domain_weight * loss_dom + cfg.lc_weight * loss_lc + 0.35 * loss_ae
            opt_sgd.zero_grad()
            loss.backward()
            opt_sgd.step()
            project_domain(backbone, cfg.spectral_cap)
        sched_sgd.step()

    backbone.eval()
    with torch.no_grad():
        fs_all = backbone.extractor(xs_all).detach()
        ft_all = backbone.extractor(xt_all).detach()
        p_cls = F.softmax(backbone.classifier(ft_all), dim=1).detach()
        acc_no_att = float(accuracy_score(yt, p_cls.argmax(1).numpy()))

    # Stage 2: Class-Balanced Multi-Head Cross-Domain Attention + Target Self-Attention (AdamW, zero distortion!)
    torch.manual_seed(seed * 100 + batch)
    catt = BalancedCrossDomainAttention(cfg.hidden_dim, n_heads=4, d_head=32, init_temp=12.0)
    opt_att = torch.optim.AdamW(catt.parameters(), lr=2e-3, weight_decay=1e-3)
    for _ in range(60):
        catt.train()
        p_loo, _ = catt(fs_all, fs_all, ys_all, num_classes=cfg.classes, mask_self=True)
        loss = F.nll_loss(p_loo.log(), ys_all)
        opt_att.zero_grad()
        loss.backward()
        opt_att.step()

    catt.eval()
    with torch.inference_mode():
        p_catt, _ = catt(ft_all, fs_all, ys_all, num_classes=cfg.classes, mask_self=False)
        p_comb = 0.75 * p_cls + 0.25 * p_catt
        p_fin = catt.sparse_target_self_attention(ft_all, p_comb, k_nn=14, alpha=0.55, steps=8)
        acc_catt = float(accuracy_score(yt, p_comb.argmax(1).numpy()))
        acc_full = float(accuracy_score(yt, p_fin.argmax(1).numpy()))

    return seed, batch, acc_no_att, acc_catt, acc_full


if __name__ == '__main__':
    mat = sio.loadmat(ROOT / 'data/UciData.mat')
    raw = list(mat['data'][0])
    labels = [a.ravel().astype(np.int64) - 1 for a in mat['label'][0]]

    tasks = [(s, b + 1, raw[0], labels[0], raw[b], labels[b]) for s in SEEDS for b in range(1, 10)]
    res = {'no_att': {}, 'catt_only': {}, 'full': {}}
    per_b = {'no_att': {b: [] for b in range(2, 11)}, 'catt_only': {b: [] for b in range(2, 11)}, 'full': {b: [] for b in range(2, 11)}}
    with ProcessPoolExecutor(max_workers=10) as pool:
        for s, b, a0, a1, a2 in pool.map(_worker, tasks):
            for k, val in [('no_att', a0), ('catt_only', a1), ('full', a2)]:
                res[k].setdefault(s, []).append(val)
                per_b[k][b].append(val)

    means = {}
    for k in ('no_att', 'catt_only', 'full'):
        sm = [float(np.mean(res[k][s])) for s in SEEDS]
        means[k] = sm
        pb = [round(float(np.mean(per_b[k][b])) * 100, 1) for b in range(2, 11)]
        print(f"[Balanced CD-AttDCAE {k:9s}] Mean = {np.mean(sm):.4%} ± {np.std(sm, ddof=1):.4%} | B2..10={pb}", flush=True)
    print(f"Paired t-test full vs no_att: p = {stats.ttest_rel(means['full'], means['no_att']).pvalue:.6f}")
