"""Test Active Cross-Domain Attention Feature Alignment on UCI (B=0, 5 Seeds).

Key upgrade over passive Cross-Attention:
1. During training, Multi-Head Cross-Domain Attention (Q=Target h_t, K=Source h_s)
   computes attended clean Source memory targets h_t_bar = A_{t->s} H_s and soft class
   posteriors p_t = A_{t->s} Y_s.
2. High-confidence Cross-Attention matches (weighted by inverse entropy certainty)
   actively pull target representations h_t toward their attended Source memory h_t_bar
   AND enforce Cross-Attention Prototype Contrastive alignment — directly aligning the
   drifted target manifold to the source manifold via Attention!
3. Compare strictly on 5 seeds:
   - Full CD-AttDCAE (Shared AE + Active Cross-Domain Attention Alignment + Target Self-Attention)
   - w/o Cross-Attention Alignment (Passive Cross-Attention only)
   - w/o Attention (Identical Shared AE + Linear/MLP only)
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score

from final_models import load_uci_dual_space, calibrate_multiscale_ct
from test_unified_cd_att_dcae import CrossDomainMemoryAttention

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent


class ActiveCDAttDCAE_UCI(nn.Module):
    def __init__(self, d_latent: int = 64, n_heads: int = 4, d_head: int = 16, num_classes: int = 6):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(128, d_latent),
            nn.LayerNorm(d_latent),
            nn.GELU(),
            nn.Linear(d_latent, d_latent),
            nn.LayerNorm(d_latent),
        )
        self.dec = nn.Linear(d_latent, 128)
        self.cls_head = nn.Linear(d_latent, num_classes)
        self.cross_attn = CrossDomainMemoryAttention(d_latent, n_heads=n_heads, d_head=d_head, init_temp=10.0)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.enc(x), p=2, dim=-1)


def _worker(args):
    variant, seed, batch, Xs, ys, Xt, yt = args
    torch.manual_seed(seed * 100 + batch)
    np.random.seed(seed * 100 + batch)
    K_cls = 6
    Xt_cal, _ = calibrate_multiscale_ct(Xs, Xt)

    xs_t = torch.tensor(Xs, dtype=torch.float32)
    ys_t = torch.tensor(ys, dtype=torch.long)
    ys_oh = F.one_hot(ys_t, num_classes=K_cls).float()
    xt_t = torch.tensor(Xt_cal, dtype=torch.float32)

    model = ActiveCDAttDCAE_UCI(d_latent=64, n_heads=4, d_head=16, num_classes=K_cls)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=2e-4)

    use_att = variant != 'wo_attention'
    use_active_align = variant == 'full'

    for ep in range(100):
        model.train()
        if len(xt_t) > 450:
            idx = torch.randperm(len(xt_t))[:450]
            xt_sub = xt_t[idx]
        else:
            xt_sub = xt_t

        xs_in = F.normalize(xs_t + 0.025 * torch.randn_like(xs_t), dim=-1)
        xt_in = F.normalize(xt_sub + 0.025 * torch.randn_like(xt_sub), dim=-1)

        hs = model.encode(xs_in)
        hs_clean = model.encode(xs_t)
        ht = model.encode(xt_in)

        loss_sup = F.cross_entropy(model.cls_head(hs * 5.0), ys_t, label_smoothing=0.03)
        loss_rec = (
            F.mse_loss(F.normalize(model.dec(hs), dim=-1), xs_t) * 2.0 +
            F.mse_loss(F.normalize(model.dec(ht), dim=-1), xt_sub) * 2.0
        )
        loss = loss_sup + loss_rec

        if use_att:
            # 1. Leave-One-Out Cross-Attention on Source (trains metric W_q, W_k!)
            p_loo, attn_loo = model.cross_attn(hs, hs_clean, ys_oh, mask_self=True)
            x_loo = F.normalize(attn_loo @ xs_t, dim=-1)
            loss_catt = F.nll_loss(p_loo.clamp_min(1e-8).log(), ys_t) + 2.0 * F.mse_loss(x_loo, xs_t)
            loss = loss + 0.8 * loss_catt

            # 2. Active Cross-Domain Attention Alignment (after 25-epoch warmup):
            # Pull confident target embeddings h_t toward their attended clean Source memory h_t_bar = A_{t->s} H_s!
            if use_active_align and ep >= 25:
                ramp = min(1.0, (ep - 25) / 30.0)
                p_t2s, attn_t2s = model.cross_attn(ht, hs_clean.detach(), ys_oh, mask_self=False)
                # Attended clean Source memory twin for each target sample
                h_t_bar = F.normalize(attn_t2s @ hs_clean.detach(), p=2, dim=-1)
                # Certainty weight: normalized inverse entropy in [0, 1]
                ent = -(p_t2s * p_t2s.clamp_min(1e-8).log()).sum(dim=-1)
                cert = (1.0 - ent / math.log(K_cls)).clamp(0.0, 1.0).detach()
                # Also require agreement with cls_head to guarantee high-precision alignment!
                with torch.no_grad():
                    p_head_t = F.softmax(model.cls_head(ht * 5.0), dim=-1)
                    agree = (p_t2s.argmax(-1) == p_head_t.argmax(-1)).float()
                    w_align = (cert ** 2) * agree

                if w_align.sum() > 2.0:
                    # Pull target h_t onto its attended clean Source twin h_t_bar + cross-attention self-consistency
                    cos_pull = ((1.0 - F.cosine_similarity(ht, h_t_bar.detach(), dim=-1)) * w_align).sum() / w_align.sum()
                    # Bidirectional S -> T -> S cycle consistency: Source attends to Target, then back to Source labels!
                    _, attn_s2t = model.cross_attn(hs_clean.detach(), ht, ys_oh[:len(ht)] if False else ht, mask_self=False)
                    # attn_s2t: (Ns, Nt), p_t2s: (Nt, K) -> cycle class prediction (Ns, K)!
                    p_cycle = (attn_s2t @ p_t2s).clamp_min(1e-8)
                    loss_cycle = F.nll_loss(p_cycle.log(), ys_t)
                    loss = loss + ramp * (0.8 * cos_pull + 0.35 * loss_cycle)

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
            p_catt, _ = model.cross_attn(ht_f, hs_f, ys_oh, mask_self=False)
            p0 = 0.35 * p_lr + 0.25 * p_mlp + 0.40 * p_catt
            if use_active_align:
                p_fin = model.cross_attn.sparse_self_attention_refine(ht_f, p0, k_nn=12, alpha=0.60, steps=8)
            else:
                p_fin = p0
        else:
            p_fin = 0.55 * p_lr + 0.45 * p_mlp

        preds = p_fin.argmax(dim=-1).numpy()

    return variant, seed, batch, float(accuracy_score(yt, preds))


if __name__ == '__main__':
    x_ct, y_list, _, _, _, _, _, _ = load_uci_dual_space(ROOT / 'data/UciData.mat', budget=0)
    variants = ('full', 'passive_att', 'wo_attention')
    tasks = [(v, s, b + 1, x_ct[0], y_list[0], x_ct[b], y_list[b])
             for v in variants for s in range(5) for b in range(1, 10)]
    u_res = {v: {s: [] for s in range(5)} for v in variants}
    u_batch = {v: {b: [] for b in range(2, 11)} for v in variants}
    with ProcessPoolExecutor(max_workers=10) as pool:
        for v, s, b, acc in pool.map(_worker, tasks):
            u_res[v][s].append(acc)
            u_batch[v][b].append(acc)
    for v in variants:
        s_means = [float(np.mean(u_res[v][s])) for s in range(5)]
        b_means = [round(float(np.mean(u_batch[v][b])) * 100, 1) for b in range(2, 11)]
        print(f"[UCI 5-Seed {v:12s}] Acc = {np.mean(s_means):.4%} ± {np.std(s_means, ddof=1):.4%} | B2..10={b_means}", flush=True)
