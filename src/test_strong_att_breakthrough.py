"""Test 16-Sensor Residual Self-Attention & T->Full-Source Memory Cross-Attention on top of AE-CDANLC (79.68%)."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys
import numpy as np
import scipy.io as sio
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


class SensorResidualMHA(nn.Module):
    """Zero-initialized 16-sensor x 8-feature Multi-Head Self-Attention residual block."""

    def __init__(self, d_tok: int = 32, n_heads: int = 4):
        super().__init__()
        self.embed = nn.Linear(8, d_tok)
        self.pos = nn.Parameter(torch.randn(1, 16, d_tok) * 0.02)
        self.norm = nn.LayerNorm(d_tok)
        self.mha = nn.MultiheadAttention(d_tok, num_heads=n_heads, dropout=0.05, batch_first=True)
        self.out_proj = nn.Linear(d_tok, 8)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        h = self.norm(self.embed(x.view(B, 16, 8)) + self.pos)
        attn_out, _ = self.mha(h, h, h, need_weights=False)
        delta = self.out_proj(attn_out).reshape(B, 128)
        return x + delta


class StrongAttDCAE(nn.Module):
    def __init__(self, config: Config, use_sensor_attn: bool = True, use_mem_attn: bool = True):
        super().__init__()
        self.use_sensor_attn = use_sensor_attn
        self.use_mem_attn = use_mem_attn
        if use_sensor_attn:
            self.sensor_attn = SensorResidualMHA(d_tok=32, n_heads=4)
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
        if use_mem_attn:
            self.cross_attn = CrossDomainMemoryAttention(config.hidden_dim, n_heads=4, d_head=32, init_temp=10.0)

    def extract(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_sensor_attn:
            x = self.sensor_attn(x)
        return self.extractor(x)


def _worker(args):
    variant, seed, batch, raw_s, ys, raw_t, yt = args
    cfg = Config()
    xs_all, xt_all = preprocess(raw_s, [raw_s, raw_t])
    ys_all = torch.from_numpy(ys.astype(np.int64))
    ys_oh_all = F.one_hot(ys_all, num_classes=cfg.classes).float()

    use_s = variant in ('sensor_only', 'dual_att')
    use_m = variant in ('mem_only', 'dual_att')

    set_seed(seed)
    model = StrongAttDCAE(cfg, use_sensor_attn=use_s, use_mem_attn=use_m)
    set_seed(seed)
    skip_layers = set()
    if use_s:
        skip_layers.add(model.sensor_attn.out_proj)
    if use_m:
        skip_layers.add(model.cross_attn.W_q)
        skip_layers.add(model.cross_attn.W_k)
    for layer in model.modules():
        if isinstance(layer, nn.Linear) and layer not in skip_layers:
            nn.init.xavier_normal_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    project_domain(model, cfg.spectral_cap)
    torch.manual_seed(seed + 10000)

    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.learning_rate, momentum=cfg.momentum, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.eta_min)
    _, target_loader = make_loaders(xs_all, ys_all, xt_all, cfg, seed)
    stratified = Stratified(ys_all.numpy(), cfg.batch_size, seed + 11000)
    persistent_target = continuous_target(target_loader)

    for epoch in range(cfg.epochs):
        model.train()
        for step in range(cfg.steps_per_epoch):
            indices = stratified.take()
            xs, ys_b = xs_all[indices], ys_all[indices]
            (xt,) = next(persistent_target)
            ramp = cfg.epochs * cfg.steps_per_epoch
            progress = min(epoch * cfg.steps_per_epoch + step, ramp - 1) / (ramp - 1)
            coeff = float(2.0 / (1.0 + np.exp(-cfg.gamma * progress)) - 1.0)

            feats = model.extract(torch.cat([xs, xt], dim=0))
            fs, ft = feats.split([len(xs), len(xt)])
            ls = model.classifier(fs)
            lt = model.classifier(ft)

            loss_cls = F.cross_entropy(ls, ys_b)

            ps = F.softmax(ls, dim=1).detach()
            pt = F.softmax(lt, dim=1).detach()
            dom_s = (fs.unsqueeze(2) * ps.unsqueeze(1)).reshape(len(xs), -1)
            dom_t = (ft.unsqueeze(2) * pt.unsqueeze(1)).reshape(len(xt), -1)
            dl_s = model.domain(GradientReversal.apply(dom_s, coeff)).squeeze(1)
            dl_t = model.domain(GradientReversal.apply(dom_t, coeff)).squeeze(1)

            ent_s = -(ps * ps.clamp_min(1e-8).log()).sum(dim=1)
            ent_t = -(pt * pt.clamp_min(1e-8).log()).sum(dim=1)
            w_s = (1.0 + torch.exp(-ent_s))
            w_t = (1.0 + torch.exp(-ent_t))
            w_s = w_s / w_s.mean()
            w_t = w_t / w_t.mean()

            loss_dom = 0.5 * (
                (F.binary_cross_entropy_with_logits(dl_s, torch.ones_like(dl_s), reduction='none') * w_s).mean() +
                (F.binary_cross_entropy_with_logits(dl_t, torch.zeros_like(dl_t), reduction='none') * w_t).mean()
            )
            loss_lc = latent_center_loss(fs, ys_b, ft, lt, cfg.classes, cfg.epsilon)

            # Drift-Conditioned Autoencoder Reconstruction
            rec_s = model.decoder(fs)
            rec_t = (1.0 + 0.5 * torch.tanh(model.target_drift_gamma)) * model.decoder(ft) + model.target_drift_beta
            loss_ae = 0.5 * (F.smooth_l1_loss(rec_s, xs) + F.smooth_l1_loss(rec_t, xt))

            loss = loss_cls + cfg.domain_weight * loss_dom + cfg.lc_weight * loss_lc + 0.35 * loss_ae

            if use_m:
                # Forward-ONLY T -> S Cross-Attention (NEVER suffers from missing target classes in batch_size=16!)
                ys_b_oh = F.one_hot(ys_b, num_classes=cfg.classes).float()
                p_loo, _ = model.cross_attn(fs, fs, ys_b_oh, mask_self=True)
                loss_catt = F.nll_loss(p_loo.clamp_min(1e-8).log(), ys_b)

                p_t2s, attn_t2s = model.cross_attn(ft, fs.detach(), ys_b_oh, mask_self=False)
                h_t_bar = attn_t2s @ fs.detach()
                cert_t = (1.0 - -(p_t2s * p_t2s.clamp_min(1e-8).log()).sum(dim=1) / math.log(cfg.classes)).clamp(0, 1).detach()
                agree = (p_t2s.argmax(1) == pt.argmax(1)).float()
                w_al = (cert_t ** 2) * agree
                if w_al.sum() > 0.5:
                    pull = ((1.0 - F.cosine_similarity(ft, h_t_bar.detach(), dim=-1)) * w_al).sum() / w_al.sum()
                else:
                    pull = fs.new_tensor(0.0)
                loss = loss + 0.30 * loss_catt + 0.35 * coeff * pull

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            project_domain(model, cfg.spectral_cap)
        scheduler.step()

    model.eval()
    with torch.inference_mode():
        fs_all = model.extract(xs_all)
        ft_all = model.extract(xt_all)
        p_cls = F.softmax(model.classifier(ft_all), dim=1)
        if use_m:
            p_catt, _ = model.cross_attn(ft_all, fs_all, ys_oh_all, mask_self=False)
            p_comb = 0.70 * p_cls + 0.30 * p_catt
            p_fin = model.cross_attn.sparse_target_self_attention(ft_all, p_comb, k_nn=12, alpha=0.50, steps=6)
        else:
            p_fin = p_cls
        preds = p_fin.argmax(dim=1).numpy()

    return variant, seed, batch, float(accuracy_score(yt, preds))


if __name__ == '__main__':
    mat = sio.loadmat(ROOT / 'data/UciData.mat')
    raw = list(mat['data'][0])
    labels = [a.ravel().astype(np.int64) - 1 for a in mat['label'][0]]

    variants = ('sensor_only', 'mem_only', 'dual_att')
    tasks = [
        (v, s, b + 1, raw[0], labels[0], raw[b], labels[b])
        for v in variants for s in SEEDS for b in range(1, 10)
    ]
    rows = {v: [] for v in variants}
    with ProcessPoolExecutor(max_workers=10) as pool:
        for v, s, b, acc in pool.map(_worker, tasks):
            rows[v].append(dict(seed=s, batch=b, acc=acc))

    for v in variants:
        sm = [float(np.mean([r['acc'] for r in rows[v] if r['seed'] == s])) for s in SEEDS]
        pb = [round(float(np.mean([r['acc'] for r in rows[v] if r['batch'] == b])) * 100, 1) for b in range(2, 11)]
        print(f"[StrongAttDCAE {v:12s}] Mean = {np.mean(sm):.4%} ± {np.std(sm, ddof=1):.4%} | B2..10={pb}", flush=True)
