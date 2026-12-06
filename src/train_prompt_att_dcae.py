"""Training routines for Prior-Aware Prompt-AttDCAE v3 on UCI E-Nose (Classification).

Solves coupled time-varying sensor drift + severe target class-prior shift (missing classes):
1. Online Target Prior Estimation (Generalized Label Shift / BBSE reweighting):
   Maintains a smooth EMA estimate of target gas proportions pi_hat_t and assigns source
   samples importance weights w_i^s = pi_hat_t[y_i^s] / pi_s[y_i^s].
2. Prior-Reweighted Canonical Sensor & Latent Alignment:
   Aligns reweighted source sensor profiles and latent [TASK] embeddings to unlabeled target
   samples, isolating pure hardware aging/drift without pushing target samples into absent classes!
3. Cross-Domain Drift-Swap Consistency + Reciprocal High-Confidence Prototype Refinement.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prompt_att_dcae import (
    PromptAttDCAE,
    orthogonality_loss,
    weighted_coral_loss,
)

torch.set_num_threads(1)


def cosine_prototype_logits(z: torch.Tensor, prototypes: torch.Tensor, scale: float = 4.5) -> torch.Tensor:
    z_norm = F.normalize(z, p=2, dim=-1)
    p_norm = F.normalize(prototypes, p=2, dim=-1)
    return scale * (z_norm @ p_norm.T)


def compute_class_prototypes(
    z: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    weights: torch.Tensor | None = None,
    fallback: torch.Tensor | None = None,
) -> torch.Tensor:
    protos = []
    for c in range(num_classes):
        mask = labels == c
        if mask.any():
            if weights is not None:
                w = weights[mask].unsqueeze(-1)
                p = (z[mask] * w).sum(dim=0) / w.sum().clamp_min(1e-6)
            else:
                p = z[mask].mean(dim=0)
            p = F.normalize(p, p=2, dim=0)
        elif fallback is not None:
            p = fallback[c]
        else:
            p = torch.zeros(z.shape[1], device=z.device, dtype=z.dtype)
        protos.append(p)
    return torch.stack(protos, dim=0)


def train_single_target_prompt_att_dcae(
    Xs_raw: np.ndarray,
    ys: np.ndarray,
    Xt_raw: np.ndarray,
    seed: int = 0,
    anchor_X_list: list[np.ndarray] | None = None,
    anchor_y_list: list[np.ndarray] | None = None,
    anchor_w_list: list[np.ndarray] | None = None,
    pair_src: torch.Tensor | None = None,
    pair_tar: torch.Tensor | None = None,
    d_model: int = 64,
    latent_dim: int = 32,
    drift_dim: int = 16,
    n_heads: int = 4,
    n_layers: int = 2,
    epochs: int = 150,
    lr: float = 2.5e-3,
    w_rec: float = 1.0,
    w_swap: float = 0.8,
    w_align: float = 0.8,
    w_proto: float = 0.6,
    w_ent: float = 0.12,
    w_orth: float = 0.1,
    w_pair: float = 3.0,
    use_triview: bool = True,
    use_affine_drift: bool = True,
    use_attention: bool = True,
    use_prior_reweight: bool = True,
    pseudo_conf: float = 0.72,
) -> tuple[PromptAttDCAE, np.ndarray, np.ndarray]:
    """Train Prior-Aware Prompt-AttDCAE on source (+ optional temporal anchors) -> target batch."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    xs_a = torch.asinh(torch.tensor(Xs_raw, dtype=torch.float32))
    ys_t = torch.tensor(ys, dtype=torch.long)
    xt_a = torch.asinh(torch.tensor(Xt_raw, dtype=torch.float32))

    num_classes = int(ys.max()) + 1
    src_counts = torch.bincount(ys_t, minlength=num_classes).float().clamp_min(1.0)
    pi_s = src_counts / src_counts.sum()
    pi_t_ema = torch.full((num_classes,), 1.0 / num_classes, dtype=torch.float32)

    model = PromptAttDCAE(
        num_tokens=16,
        token_dim=8,
        d_model=d_model,
        latent_dim=latent_dim,
        drift_dim=drift_dim,
        n_heads=n_heads,
        n_layers=n_layers,
        num_outputs=num_classes,
        task='classification',
        dropout=0.1,
        use_triview=use_triview,
        use_affine_drift=use_affine_drift,
        use_attention=use_attention,
    )

    anc_batches = []
    if anchor_X_list:
        for ax, ay, aw in zip(anchor_X_list, anchor_y_list, anchor_w_list):
            if len(ax) >= 15:
                anc_batches.append((
                    torch.asinh(torch.tensor(ax, dtype=torch.float32)),
                    torch.tensor(ay, dtype=torch.long),
                    torch.tensor(aw, dtype=torch.float32),
                ))

    has_pairs = pair_src is not None and pair_tar is not None and len(pair_src) > 0
    if has_pairs:
        ps_a = torch.asinh(pair_src.to(torch.float32))
        pt_a = torch.asinh(pair_tar.to(torch.float32))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.1)

    warmup = int(epochs * 0.25)

    for ep in range(epochs):
        model.train()
        if len(xt_a) > 450:
            t_idx = torch.randperm(len(xt_a))[:450]
            xt_sub = xt_a[t_idx]
        else:
            xt_sub = xt_a

        logits_s, rec_s, _, xcal_s, zs_task, zs_drift, gamma_s, beta_s = model.forward_asinh(xs_a, pool_batch=True)
        logits_t, rec_t, xclean_t, xcal_t, zt_task, zt_drift, gamma_t, beta_t = model.forward_asinh(xt_sub, pool_batch=True)

        # 1. Supervised classification + spherical prototype loss
        protos_s = compute_class_prototypes(zs_task, ys_t, num_classes)
        proto_logits_s = cosine_prototype_logits(zs_task, protos_s)
        loss_sup = F.cross_entropy(logits_s, ys_t, label_smoothing=0.03) + 0.5 * F.cross_entropy(proto_logits_s, ys_t)

        if anc_batches:
            loss_anc = xs_a.new_tensor(0.0)
            z_sup = [zs_task]
            y_sup = [ys_t]
            w_sup = [torch.ones(len(ys_t), dtype=torch.float32)]
            for ax_a, ay_t, aw_t in anc_batches[-2:]:  # 2 most recent chronological stepping stones
                if len(ax_a) > 350:
                    aidx = torch.randperm(len(ax_a))[:350]
                    ax_s, ay_s, aw_s = ax_a[aidx], ay_t[aidx], aw_t[aidx]
                else:
                    ax_s, ay_s, aw_s = ax_a, ay_t, aw_t
                log_a, rec_a, _, _, za_task, _, _, _ = model.forward_asinh(ax_s, pool_batch=True)
                ce_a = (F.cross_entropy(log_a, ay_s, reduction='none') * aw_s).mean()
                loss_anc = loss_anc + 0.6 * ce_a + 0.2 * F.mse_loss(rec_a, ax_s)
                z_sup.append(za_task)
                y_sup.append(ay_s)
                w_sup.append(aw_s * 0.8)
            loss_sup = loss_sup + loss_anc / min(len(anc_batches), 2)
            protos_ref = compute_class_prototypes(
                torch.cat(z_sup, 0), torch.cat(y_sup, 0), num_classes,
                weights=torch.cat(w_sup, 0), fallback=protos_s
            )
        else:
            protos_ref = protos_s

        # 2. Autoencoder Reconstruction + Source Canonical Identity Anchor
        # Source is the clean reference frame -> xcal_s == xs_a, gamma_s == 0, beta_s == 0
        loss_rec = F.mse_loss(rec_s, xs_a) + F.mse_loss(rec_t, xt_sub)
        loss_anchor = (
            F.mse_loss(xcal_s, xs_a) * 3.0 +
            (gamma_s.pow(2).mean() + beta_s.pow(2).mean()) * 2.0 +
            F.mse_loss(xclean_t, xcal_t.detach()) * 0.5
        )

        # 3. Task-Drift Orthogonality
        loss_orth = orthogonality_loss(
            torch.cat([zs_task, zt_task], dim=0),
            torch.cat([zs_drift, zt_drift], dim=0),
        )

        loss = loss_sup + w_rec * (loss_rec + loss_anchor) + w_orth * loss_orth

        # 4. Cross-Domain Drift-Swap Synthesis & Cycle Consistency
        if ep >= warmup // 2 and w_swap > 0.0:
            ridx = torch.randint(0, len(zt_drift), (len(xs_a),))
            sampled_zd_t = zt_drift[ridx].detach()
            x_s2t = model.apply_drift_asinh(xs_a, sampled_zd_t)
            zs2t_task, zs2t_drift, xcal_s2t = model.encode_asinh(x_s2t, pool_batch=True)
            logits_s2t = model.head(zs2t_task * 4.0)
            loss_swap = (
                1.0 - F.cosine_similarity(zs2t_task, zs_task.detach(), dim=-1).mean() +
                0.5 * F.mse_loss(xcal_s2t, xs_a) +
                0.5 * F.cross_entropy(logits_s2t, ys_t, label_smoothing=0.03) +
                0.25 * F.mse_loss(zs2t_drift, sampled_zd_t)
            )
            ramp = min(1.0, (ep - warmup // 2) / max(1, warmup))
            loss = loss + w_swap * ramp * loss_swap

        # 5. Prior-Aware Unsupervised Alignment & Prototype Refinement
        if ep >= warmup:
            ramp = min(1.0, (ep - warmup) / max(1, warmup))
            prob_h = F.softmax(logits_t, dim=-1)
            prob_p = F.softmax(cosine_prototype_logits(zt_task, protos_ref.detach()), dim=-1)
            probs = 0.5 * (prob_h + prob_p)

            # Update smooth EMA estimate of target class prior (allows missing classes -> ~0!)
            with torch.no_grad():
                soft_t = F.softmax(0.5 * (logits_t + cosine_prototype_logits(zt_task, protos_ref)) / 1.5, dim=-1)
                pi_t_ema = 0.85 * pi_t_ema + 0.15 * soft_t.mean(dim=0)

            if use_prior_reweight:
                class_ratio = (pi_t_ema / pi_s).clamp(0.02, 5.0)
                ws = class_ratio[ys_t].detach()
            else:
                ws = None

            if w_align > 0.0:
                # Align BOTH calibrated sensor space xcal_t and latent [TASK] space zt_task
                # against prior-reweighted source distribution!
                loss_align = (
                    0.5 * weighted_coral_loss(xs_a, xcal_t, ws=ws) +
                    0.5 * weighted_coral_loss(zs_task, zt_task, ws=ws)
                )
                loss = loss + w_align * ramp * loss_align

            if w_ent > 0.0:
                cond_ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1).mean()
                loss = loss + w_ent * ramp * cond_ent

            if w_proto > 0.0:
                with torch.no_grad():
                    agree = prob_h.argmax(dim=-1) == prob_p.argmax(dim=-1)
                    conf, pseudo_y = probs.detach().max(dim=-1)
                    valid = agree & (conf >= pseudo_conf)

                if valid.sum() >= 6:
                    loss_pl = (F.cross_entropy(logits_t[valid], pseudo_y[valid], reduction='none') * conf[valid]).mean()
                    proto_pull = xs_a.new_tensor(0.0)
                    present = 0
                    for c in range(num_classes):
                        cmask = valid & (pseudo_y == c)
                        if cmask.sum() >= 3:
                            wc = conf[cmask].unsqueeze(-1)
                            pt_c = F.normalize((zt_task[cmask] * wc).sum(0) / wc.sum(), p=2, dim=0)
                            proto_pull = proto_pull + (1.0 - F.cosine_similarity(pt_c.unsqueeze(0), protos_ref[c].detach().unsqueeze(0))).squeeze()
                            present += 1
                    if present > 0:
                        loss_pl = loss_pl + 0.5 * (proto_pull / present)
                    loss = loss + w_proto * ramp * loss_pl

        # 6. Optional Few-Shot Calibration Pair Supervision (when budget > 0)
        if has_pairs:
            zp_s, _, xcal_ps = model.encode_asinh(ps_a, pool_batch=False)
            zp_t, _, xcal_pt = model.encode_asinh(pt_a, pool_batch=False)
            loss_pair = (
                (1.0 - F.cosine_similarity(zp_s, zp_t, dim=-1).mean()) +
                F.mse_loss(xcal_pt, ps_a)
            )
            loss = loss + w_pair * loss_pair

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

    model.eval()
    with torch.inference_mode():
        zs_f, _, _ = model.encode_asinh(xs_a, pool_batch=True)
        if anc_batches:
            z_list = [zs_f]
            y_list = [ys_t]
            w_list = [torch.ones(len(ys_t), dtype=torch.float32)]
            for ax_a, ay_t, aw_t in anc_batches[-2:]:
                za_f, _, _ = model.encode_asinh(ax_a, pool_batch=True)
                z_list.append(za_f)
                y_list.append(ay_t)
                w_list.append(aw_t * 0.8)
            protos_f = compute_class_prototypes(
                torch.cat(z_list, 0), torch.cat(y_list, 0), num_classes,
                weights=torch.cat(w_list, 0)
            )
        else:
            protos_f = compute_class_prototypes(zs_f, ys_t, num_classes)

        zt_f, _, _ = model.encode_asinh(xt_a, pool_batch=True)
        p_h = F.softmax(model.head(zt_f * 4.0), dim=-1)
        p_p = F.softmax(cosine_prototype_logits(zt_f, protos_f), dim=-1)
        # Apply gentle prior-shift Bayes adjustment using estimated pi_t_ema / pi_s!
        raw_probs = 0.5 * (p_h + p_p)
        if use_prior_reweight:
            prior_factor = (pi_t_ema / pi_s).clamp(0.1, 3.0).pow(0.35)
            adj_probs = raw_probs * prior_factor.unsqueeze(0)
            adj_probs = adj_probs / adj_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        else:
            adj_probs = raw_probs
        final_probs = adj_probs.numpy()
        preds = final_probs.argmax(axis=1)
        confs = final_probs.max(axis=1)

    return model, preds, confs
