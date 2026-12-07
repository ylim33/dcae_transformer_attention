"""Test Transferable Sensor Attention Autoencoder (T-AttDCAE) on UCI (5 seeds, B=0).

Key Innovation (inspired by TADA AAAI 2019 / TVT AAAI 2022, tailored to 16-MOX sensor arrays):
- Instead of treating all 16 physical MOX sensors equally during drift compensation, a lightweight
  per-sensor domain discriminator D_sensor scores each sensor k in {1..16}.
- Sensors with high domain-confusion entropy H(D_sensor(x_k)) are domain-invariant (low drift)
  and receive higher Transferability Attention weight a_k = (1 + H(D_k)); severely drifted sensors
  receive lower weight.
- Coupled with Cross-Sensor Multi-Head Attention (separate low-LR AdamW param group!) and
  Drift-Conditioned Autoencoder reconstruction on top of the arcsinh + CDANLC backbone.
"""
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

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2, 3, 4]


class TransferableSensorAttention(nn.Module):
    """Per-Sensor Transferability Attention + Multi-Head Cross-Sensor Attention (16 sensors x 8 features)."""

    def __init__(self, d_tok: int = 24, n_heads: int = 4, use_mha: bool = True):
        super().__init__()
        self.use_mha = use_mha
        # Per-sensor lightweight domain discriminator: 16 sensors x 8 features -> 16 domain logits
        self.sensor_disc = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )
        # Learnable temperature/strength of transferability attention (zero-init -> identity at step 0!)
        self.att_strength = nn.Parameter(torch.tensor(0.0))

        if use_mha:
            # Lightweight cross-sensor Self-Attention conditioned on transferability weights
            self.tok_in = nn.Linear(8, d_tok)
            self.pos = nn.Parameter(torch.randn(1, 16, d_tok) * 0.02)
            self.norm = nn.LayerNorm(d_tok)
            self.mha = nn.MultiheadAttention(d_tok, num_heads=n_heads, dropout=0.05, batch_first=True)
            self.gate_out = nn.Linear(d_tok, 1)
            nn.init.zeros_(self.gate_out.weight)
            nn.init.zeros_(self.gate_out.bias)

    def forward(self, x: torch.Tensor, grl_coeff: float = 0.0):
        B = x.shape[0]
        xs = x.view(B, 16, 8)
        # Per-sensor domain logits for transferability estimation
        d_logits = self.sensor_disc(GradientReversal.apply(xs, grl_coeff)).squeeze(-1)  # (B, 16)
        with torch.no_grad():
            p_dom = torch.sigmoid(d_logits)
            # Binary entropy normalized to [0, 1]: 1 = perfectly domain-invariant sensor, 0 = heavily drifted sensor!
            h_dom = -(p_dom * p_dom.clamp_min(1e-6).log() + (1.0 - p_dom) * (1.0 - p_dom).clamp_min(1e-6).log()) / math.log(2.0)
            # Batch-mean sensor transferability centered around 0
            h_centered = h_dom - h_dom.mean(dim=1, keepdim=True)

        alpha = 0.6 * torch.tanh(self.att_strength)
        w_trans = 1.0 + alpha * h_centered  # (B, 16)

        if self.use_mha:
            h = self.norm(self.tok_in(xs) + self.pos)
            attn_out, attn_w = self.mha(h, h, h, need_weights=False)
            w_mha = 1.0 + 0.35 * torch.tanh(self.gate_out(attn_out).squeeze(-1))  # (B, 16)
            w_total = w_trans * w_mha
        else:
            w_total = w_trans

        # Normalize average weight to 1.0 so global feature norm stays exact
        w_total = w_total / w_total.mean(dim=1, keepdim=True).clamp_min(1e-4)
        x_att = (xs * w_total.unsqueeze(-1)).reshape(B, 128)
        return x_att, d_logits, w_total


class TAttDCAE(nn.Module):
    def __init__(self, config: Config, use_sensor_att: bool = True, use_mha: bool = True, use_dsbn: bool = False):
        super().__init__()
        self.use_sensor_att = use_sensor_att
        self.use_dsbn = use_dsbn
        if use_sensor_att:
            self.sensor_att = TransferableSensorAttention(d_tok=24, n_heads=4, use_mha=use_mha)

        self.fc = nn.Linear(config.input_dim, config.hidden_dim)
        self.bn_s = nn.BatchNorm1d(config.hidden_dim)
        if use_dsbn:
            self.bn_t = nn.BatchNorm1d(config.hidden_dim)
        self.act = nn.ReLU()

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

    def encode_pair(self, xs: torch.Tensor, xt: torch.Tensor, coeff: float):
        if self.use_sensor_att:
            xs_a, ds_s, _ = self.sensor_att(xs, grl_coeff=coeff * 0.5)
            xt_a, ds_t, _ = self.sensor_att(xt, grl_coeff=coeff * 0.5)
        else:
            xs_a, xt_a, ds_s, ds_t = xs, xt, None, None

        if self.use_dsbn:
            fs = self.act(self.bn_s(self.fc(xs_a)))
            ft = self.act(self.bn_t(self.fc(xt_a)))
        else:
            h = self.act(self.bn_s(self.fc(torch.cat([xs_a, xt_a], dim=0))))
            fs, ft = h.split([len(xs), len(xt)])
        return fs, ft, ds_s, ds_t

    def encode_eval(self, x: torch.Tensor, is_target: bool = True) -> torch.Tensor:
        if self.use_sensor_att:
            x, _, _ = self.sensor_att(x, grl_coeff=0.0)
        bn = self.bn_t if (self.use_dsbn and is_target) else self.bn_s
        return self.act(bn(self.fc(x)))


def _worker(args):
    variant, seed, batch, raw_s, ys, raw_t, yt = args
    cfg = Config()
    xs_all, xt_all = preprocess(raw_s, [raw_s, raw_t])
    ys_all = torch.from_numpy(ys.astype(np.int64))

    use_att = variant in ('tada_only', 'tada_mha', 'tada_mha_dsbn')
    use_mha = variant in ('tada_mha', 'tada_mha_dsbn')
    use_dsbn = variant == 'tada_mha_dsbn'

    set_seed(seed)
    model = TAttDCAE(cfg, use_sensor_att=use_att, use_mha=use_mha, use_dsbn=use_dsbn)
    set_seed(seed)
    skip = set()
    if use_mha:
        skip.add(model.sensor_att.gate_out)
    for layer in model.modules():
        if isinstance(layer, nn.Linear) and layer not in skip:
            nn.init.xavier_normal_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    project_domain(model, cfg.spectral_cap)
    torch.manual_seed(seed + 10000)

    # Separate optimizers: SGD(0.03) for BN+Linear backbone, AdamW(1e-3) for Attention module!
    att_params = list(model.sensor_att.parameters()) if use_att else []
    att_ids = {id(p) for p in att_params}
    base_params = [p for p in model.parameters() if id(p) not in att_ids]

    opt_sgd = torch.optim.SGD(base_params, lr=cfg.learning_rate, momentum=cfg.momentum, weight_decay=1e-4)
    sched_sgd = torch.optim.lr_scheduler.CosineAnnealingLR(opt_sgd, T_max=cfg.epochs, eta_min=cfg.eta_min)
    opt_att = torch.optim.AdamW(att_params, lr=1.5e-3, weight_decay=1e-3) if att_params else None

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

            fs, ft, ds_s, ds_t = model.encode_pair(xs, xt, coeff)
            ls, lt = model.classifier(fs), model.classifier(ft)

            loss_cls = F.cross_entropy(ls, ys_b)
            ps, pt = F.softmax(ls, dim=1).detach(), F.softmax(lt, dim=1).detach()
            dom_s = (fs.unsqueeze(2) * ps.unsqueeze(1)).reshape(len(xs), -1)
            dom_t = (ft.unsqueeze(2) * pt.unsqueeze(1)).reshape(len(xt), -1)
            dl_s = model.domain(GradientReversal.apply(dom_s, coeff)).squeeze(1)
            dl_t = model.domain(GradientReversal.apply(dom_t, coeff)).squeeze(1)

            ent_s = -(ps * ps.clamp_min(1e-8).log()).sum(dim=1)
            ent_t = -(pt * pt.clamp_min(1e-8).log()).sum(dim=1)
            w_s = (1.0 + torch.exp(-ent_s)); w_s = w_s / w_s.mean()
            w_t = (1.0 + torch.exp(-ent_t)); w_t = w_t / w_t.mean()

            loss_dom = 0.5 * (
                (F.binary_cross_entropy_with_logits(dl_s, torch.ones_like(dl_s), reduction='none') * w_s).mean() +
                (F.binary_cross_entropy_with_logits(dl_t, torch.zeros_like(dl_t), reduction='none') * w_t).mean()
            )
            loss_lc = latent_center_loss(fs, ys_b, ft, lt, cfg.classes, cfg.epsilon)
            rec_s = model.decoder(fs)
            rec_t = (1.0 + 0.5 * torch.tanh(model.target_drift_gamma)) * model.decoder(ft) + model.target_drift_beta
            loss_ae = 0.5 * (F.smooth_l1_loss(rec_s, xs) + F.smooth_l1_loss(rec_t, xt))

            loss = loss_cls + cfg.domain_weight * loss_dom + cfg.lc_weight * loss_lc + 0.35 * loss_ae

            if use_att:
                loss_sdom = 0.5 * (
                    F.binary_cross_entropy_with_logits(ds_s, torch.ones_like(ds_s)) +
                    F.binary_cross_entropy_with_logits(ds_t, torch.zeros_like(ds_t))
                )
                loss = loss + 0.25 * loss_sdom

            opt_sgd.zero_grad()
            if opt_att is not None:
                opt_att.zero_grad()
            loss.backward()
            opt_sgd.step()
            if opt_att is not None:
                opt_att.step()
            project_domain(model, cfg.spectral_cap)
        sched_sgd.step()

    model.eval()
    with torch.inference_mode():
        ft_eval = model.encode_eval(xt_all, is_target=True)
        preds = model.classifier(ft_eval).argmax(dim=1).numpy()

    return variant, seed, batch, float(accuracy_score(yt, preds))


if __name__ == '__main__':
    mat = sio.loadmat(ROOT / 'data/UciData.mat')
    raw = list(mat['data'][0])
    labels = [a.ravel().astype(np.int64) - 1 for a in mat['label'][0]]

    variants = ('no_att', 'tada_only', 'tada_mha', 'tada_mha_dsbn')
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
        print(f"[T-AttDCAE {v:14s}] Mean = {np.mean(sm):.4%} ± {np.std(sm, ddof=1):.4%} | B2..10={bl}", flush=True)
    for v in ('tada_only', 'tada_mha', 'tada_mha_dsbn'):
        p = stats.ttest_rel(means[v], means['no_att']).pvalue
        print(f"Paired t-test {v} vs no_att: p = {p:.6f}")
