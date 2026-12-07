"""Test Decoupled-Optimizer CD-AttDCAE (SGD for AE-CDANLC backbone + AdamW for Full-Bank Cross-Domain Attention)."""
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
from test_cd_att_dcae_v2_strong import CrossDomainMemoryAttention

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2, 3, 4]


class AECDANBackbone(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.extractor = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.BatchNorm1d(config.hidden_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Linear(config.hidden_dim, config.input_dim)
        self.target_drift_gamma = nn.Parameter(torch.zeros(1, config.input_dim))
        self.target_drift_beta = nn.Parameter(torch.zeros(1, config.input_dim))
        self.classifier = nn.Linear(config.hidden_dim, config.classes)
        self.domain = nn.Sequential(
            nn.Linear(config.hidden_dim * config.classes, config.domain_hidden),
            nn.ReLU(),
            nn.Linear(config.domain_hidden, config.domain_hidden),
            nn.ReLU(),
            nn.Linear(config.domain_hidden, 1),
        )


def _worker(args):
    seed, batch, raw_s, ys, raw_t, yt = args
    cfg = Config()
    xs_all, xt_all = preprocess(raw_s, [raw_s, raw_t])
    ys_all = torch.from_numpy(ys.astype(np.int64))
    ys_oh_all = F.one_hot(ys_all, num_classes=cfg.classes).float()

    # Stage 1: Native SGD training of Drift-Conditioned AE-CDANLC backbone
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

    # Stage 2: AdamW Multi-Head Cross-Domain Memory Attention + Target Self-Attention on Full Source Bank!
    torch.manual_seed(seed * 100 + batch)
    catt = CrossDomainMemoryAttention(cfg.hidden_dim, n_heads=4, d_head=32, init_temp=10.0)
    # Lightweight residual attention adapter refining ft_all -> aligned space
    t_adapter = nn.Sequential(
        nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        nn.LayerNorm(cfg.hidden_dim),
        nn.GELU(),
        nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
    )
    nn.init.zeros_(t_adapter[-1].weight)
    nn.init.zeros_(t_adapter[-1].bias)

    opt_att = torch.optim.AdamW(list(catt.parameters()) + list(t_adapter.parameters()), lr=2e-3, weight_decay=1e-3)
    for ep in range(70):
        catt.train(); t_adapter.train()
        ft_sub = ft_all[torch.randperm(len(ft_all))[:450]] if len(ft_all) > 450 else ft_all
        p_sub = p_cls[:len(ft_sub)] if len(ft_all) <= 450 else None
        if len(ft_all) > 450:
            idx = torch.randperm(len(ft_all))[:450]
            ft_sub, p_sub = ft_all[idx], p_cls[idx]
        else:
            ft_sub, p_sub = ft_all, p_cls

        fs_ref = F.normalize(fs_all + 0.25 * t_adapter(fs_all), dim=-1)
        ft_ref = F.normalize(ft_sub + 0.25 * t_adapter(ft_sub), dim=-1)

        # Full-bank Source LOO Cross-Attention!
        p_loo, _ = catt(fs_ref, fs_ref, ys_oh_all, mask_self=True)
        loss_loo = F.nll_loss(p_loo.clamp_min(1e-8).log(), ys_all)

        # Forward T -> Full Source Bank Cross-Attention Alignment (high-certainty agreement pull)
        p_t2s, attn_t2s = catt(ft_ref, fs_ref.detach(), ys_oh_all, mask_self=False)
        h_bar = F.normalize(attn_t2s @ fs_ref.detach(), dim=-1)
        ent = -(p_t2s * p_t2s.clamp_min(1e-8).log()).sum(dim=1)
        cert = (1.0 - ent / math.log(cfg.classes)).clamp(0.0, 1.0).detach()
        agree = (p_t2s.argmax(1) == p_sub.argmax(1)).float()
        w_al = (cert ** 2) * agree
        pull = ((1.0 - F.cosine_similarity(ft_ref, h_bar.detach(), dim=-1)) * w_al).sum() / w_al.sum().clamp_min(1.0)

        # Anchor source residual near zero so source topology stays exact
        loss = loss_loo + 0.5 * pull + 0.2 * t_adapter(fs_all).pow(2).mean()
        opt_att.zero_grad()
        loss.backward()
        opt_att.step()

    catt.eval(); t_adapter.eval()
    with torch.inference_mode():
        fs_f = F.normalize(fs_all + 0.25 * t_adapter(fs_all), dim=-1)
        ft_f = F.normalize(ft_all + 0.25 * t_adapter(ft_all), dim=-1)
        p_catt, _ = catt(ft_f, fs_f, ys_oh_all, mask_self=False)
        p_comb = 0.65 * p_cls + 0.35 * p_catt
        p_fin = catt.sparse_target_self_attention(ft_f, p_comb, k_nn=14, alpha=0.55, steps=8)
        acc_catt_only = float(accuracy_score(yt, p_comb.argmax(1).numpy()))
        acc_full = float(accuracy_score(yt, p_fin.argmax(1).numpy()))

    return seed, batch, acc_no_att, acc_catt_only, acc_full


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
        print(f"[Decoupled CD-AttDCAE {k:9s}] Mean = {np.mean(sm):.4%} ± {np.std(sm, ddof=1):.4%} | B2..10={pb}", flush=True)
    print(f"Paired t-test full vs no_att: p = {stats.ttest_rel(means['full'], means['no_att']).pvalue:.6f}")
