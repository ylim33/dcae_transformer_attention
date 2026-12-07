"""Test CD-AttDCAE v2 (Autoencoder + Bidirectional Cross-Domain Attention + Conditional Adversarial)
against the strong bachelor thesis baselines (DANN 73.70%, DANNLC 74.79%, CDAN 77.90%, CDANLC 79.19%)
on the exact same UciData.mat, arcsinh preprocessing, and 5 seeds [0, 1, 2, 3, 4].
"""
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
from utils import Stratified, continuous_target, make_loaders, repeat

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2, 3, 4]


class CrossDomainMemoryAttention(nn.Module):
    """Multi-Head Cross-Domain Attention (Q=Target, K=Source Memory, V=Source Labels/Features)."""

    def __init__(self, d_in: int, n_heads: int = 4, d_head: int = 32, init_temp: float = 10.0):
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
        self, h_q: torch.Tensor, h_k: torch.Tensor, v_mat: torch.Tensor, mask_self: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        Nq, Nk = len(h_q), len(h_k)
        scale = self.log_temp.exp().clamp(2.0, 25.0)
        Q = F.normalize(self.W_q(h_q).view(Nq, self.n_heads, self.d_head), p=2, dim=-1)
        K = F.normalize(self.W_k(h_k).view(Nk, self.n_heads, self.d_head), p=2, dim=-1)
        logits = scale * torch.einsum('qhd,khd->hqk', Q, K)
        if mask_self and Nq == Nk:
            eye = torch.eye(Nq, dtype=torch.bool, device=h_q.device).unsqueeze(0)
            logits = logits.masked_fill(eye, -1e9)
        attn = F.softmax(logits, dim=-1).mean(dim=0)
        return attn @ v_mat, attn

    def sparse_target_self_attention(
        self, h_t: torch.Tensor, init_probs: torch.Tensor, k_nn: int = 12, alpha: float = 0.50, steps: int = 6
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


class CDAttDCAE_Strong(nn.Module):
    """Autoencoder + Conditional Adversarial + Bidirectional Cross-Domain Multi-Head Attention."""

    def __init__(self, config: Config, n_heads: int = 4, use_attention: bool = True, use_ae: bool = True):
        super().__init__()
        self.use_attention = use_attention
        self.use_ae = use_ae
        self.extractor = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.BatchNorm1d(config.hidden_dim),
            nn.ReLU(),
        )
        # Denoising Autoencoder Decoder reconstructing clean arcsinh features
        self.decoder = nn.Linear(config.hidden_dim, config.input_dim)
        # Drift-conditioned affine bias for target reconstruction (DCAE heritage!)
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
        if use_attention:
            self.cross_attn = CrossDomainMemoryAttention(config.hidden_dim, n_heads=n_heads, d_head=32, init_temp=10.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extractor(x))


def _worker(args):
    variant, seed, batch, raw_s, ys, raw_t, yt = args
    cfg = Config()
    xs_all, xt_all = preprocess(raw_s, [raw_s, raw_t])
    ys_all = torch.from_numpy(ys.astype(np.int64))
    ys_oh_all = F.one_hot(ys_all, num_classes=cfg.classes).float()

    set_seed(seed)
    use_att = variant in ('full', 'full_no_ae')
    use_ae = variant in ('full', 'ae_cdanlc_no_att')
    model = CDAttDCAE_Strong(cfg, n_heads=4, use_attention=use_att, use_ae=use_ae)
    set_seed(seed)
    for layer in model.modules():
        if isinstance(layer, nn.Linear) and layer not in (
            (model.cross_attn.W_q, model.cross_attn.W_k) if use_att else ()
        ):
            nn.init.xavier_normal_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    project_domain(model, cfg.spectral_cap)
    torch.manual_seed(seed + 10000)

    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.learning_rate, momentum=cfg.momentum, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.eta_min)
    source_loader, target_loader = make_loaders(xs_all, ys_all, xt_all, cfg, seed)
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

            feats = model.extractor(torch.cat([xs, xt], dim=0))
            fs, ft = feats.split([len(xs), len(xt)])
            ls = model.classifier(fs)
            lt = model.classifier(ft)

            loss_cls = F.cross_entropy(ls, ys_b)

            # Conditional Adversarial Alignment (CDAN) + Entropy conditioning (+E)
            ps = F.softmax(ls, dim=1).detach()
            pt = F.softmax(lt, dim=1).detach()
            dom_s = (fs.unsqueeze(2) * ps.unsqueeze(1)).reshape(len(xs), -1)
            dom_t = (ft.unsqueeze(2) * pt.unsqueeze(1)).reshape(len(xt), -1)
            dl_s = model.domain(GradientReversal.apply(dom_s, coeff)).squeeze(1)
            dl_t = model.domain(GradientReversal.apply(dom_t, coeff)).squeeze(1)

            # Entropy-aware weighting (CDAN+E)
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
            loss = loss_cls + cfg.domain_weight * loss_dom + cfg.lc_weight * loss_lc

            # Drift-Conditioned Autoencoder Reconstruction (DCAE heritage!)
            if use_ae:
                rec_s = model.decoder(fs)
                rec_t_clean = model.decoder(ft)
                rec_t = (1.0 + 0.5 * torch.tanh(model.target_drift_gamma)) * rec_t_clean + model.target_drift_beta
                loss_ae = 0.5 * (F.smooth_l1_loss(rec_s, xs) + F.smooth_l1_loss(rec_t, xt))
                loss = loss + 0.35 * loss_ae

            # Bidirectional Multi-Head Cross-Domain Memory Attention
            if use_att:
                ys_b_oh = F.one_hot(ys_b, num_classes=cfg.classes).float()
                # 1. Source LOO Cross-Attention (trains multi-head metric W_q, W_k)
                p_loo, _ = model.cross_attn(fs, fs, ys_b_oh, mask_self=True)
                loss_catt = F.nll_loss(p_loo.clamp_min(1e-8).log(), ys_b)

                # 2. Bidirectional T -> S memory pull & S -> T -> S cycle consistency!
                p_t2s, attn_t2s = model.cross_attn(ft, fs.detach(), ys_b_oh, mask_self=False)
                h_t_bar = attn_t2s @ fs.detach()
                cert_t = (1.0 - -(p_t2s * p_t2s.clamp_min(1e-8).log()).sum(dim=1) / math.log(cfg.classes)).clamp(0, 1).detach()
                agree = (p_t2s.argmax(1) == pt.argmax(1)).float()
                w_al = (cert_t ** 2) * agree
                if w_al.sum() > 0.5:
                    pull = ((1.0 - F.cosine_similarity(ft, h_t_bar.detach(), dim=-1)) * w_al).sum() / w_al.sum()
                else:
                    pull = fs.new_tensor(0.0)
                _, attn_s2t = model.cross_attn(fs.detach(), ft, ft, mask_self=False)
                p_cyc = (attn_s2t @ p_t2s).clamp_min(1e-8)
                loss_cyc = F.nll_loss(p_cyc.log(), ys_b)
                loss = loss + 0.4 * loss_catt + coeff * (0.4 * pull + 0.25 * loss_cyc)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            project_domain(model, cfg.spectral_cap)
        scheduler.step()

    model.eval()
    with torch.inference_mode():
        # Update BN running stats gently on target or standard eval (exact parity with bachelor thesis!)
        fs_all = model.extractor(xs_all)
        ft_all = model.extractor(xt_all)
        p_cls = F.softmax(model.classifier(ft_all), dim=1)
        if use_att:
            p_catt, _ = model.cross_attn(ft_all, fs_all, ys_oh_all, mask_self=False)
            p_comb = 0.65 * p_cls + 0.35 * p_catt
            p_fin = model.cross_attn.sparse_target_self_attention(ft_all, p_comb, k_nn=12, alpha=0.45, steps=6)
        else:
            p_fin = p_cls
        preds = p_fin.argmax(dim=1).numpy()

    return variant, seed, batch, float(accuracy_score(yt, preds))


if __name__ == '__main__':
    mat = sio.loadmat(ROOT / 'data/UciData.mat')
    raw = list(mat['data'][0])
    labels = [a.ravel().astype(np.int64) - 1 for a in mat['label'][0]]

    variants = ('full', 'full_no_ae', 'ae_cdanlc_no_att')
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
        print(f"[Strong-CD-AttDCAE {v:16s}] Mean = {np.mean(sm):.4%} ± {np.std(sm, ddof=1):.4%} | B2..10={pb}", flush=True)
