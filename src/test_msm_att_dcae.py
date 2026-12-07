"""Fast 10-second verification: Masked-Sensor Self-Attention Autoencoder (MSM-PromptAttDCAE) on UCI B=0."""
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

from uci_prompt_att_dcae import load_uci_clifford_tuma, build_calibrated_views
from prompt_att_dcae import CrossChannelSelfAttentionBlock, orthogonality_loss, deep_coral_loss, manifold_graph_propagation

torch.set_num_threads(1)


class MaskedSensorPromptAttDCAE(nn.Module):
    """16-Sensor Self-Attention Autoencoder with Masked-Sensor Pretraining & Drift-Prompted Affine Decoder."""

    def __init__(self, d_model=64, latent_dim=48, drift_dim=16, n_heads=4, n_layers=2, num_outputs=6):
        super().__init__()
        self.num_tokens = 16
        self.token_dim = 8
        self.input_dim = 128
        self.latent_dim = latent_dim

        self.token_embed = nn.Sequential(
            nn.Linear(8 * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)
        self.task_prompt = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.drift_prompt = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.blocks = nn.ModuleList([
            CrossChannelSelfAttentionBlock(d_model, n_heads=n_heads, mlp_ratio=2.0, dropout=0.1)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        self.task_proj = nn.Sequential(
            nn.Linear(d_model * 2, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.res_skip = nn.Linear(128, latent_dim)
        self.drift_proj = nn.Sequential(
            nn.Linear(d_model, drift_dim),
            nn.Tanh(),
        )

        # Token-level & global canonical decoder
        self.clean_decoder = nn.Sequential(
            nn.Linear(latent_dim, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, 128),
        )
        self.fwd_gamma = nn.Linear(drift_dim, 128)
        self.fwd_beta = nn.Linear(drift_dim, 128)
        nn.init.zeros_(self.fwd_gamma.weight)
        nn.init.zeros_(self.fwd_gamma.bias)
        nn.init.zeros_(self.fwd_beta.weight)
        nn.init.zeros_(self.fwd_beta.bias)

        self.head = nn.Linear(latent_dim, num_outputs)

    def encode(self, x_cal: torch.Tensor, x_raw: torch.Tensor, sensor_mask: torch.Tensor | None = None, return_attn: bool = False):
        B = x_cal.shape[0]
        t_cal = x_cal.view(B, 16, 8)
        t_diff = (x_raw - x_cal).view(B, 16, 8)
        c_mean = t_cal.mean(dim=1, keepdim=True)
        c_std = t_cal.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
        t_con = (t_cal - c_mean) / c_std

        tok = self.token_embed(torch.cat([t_cal, t_diff, t_con], dim=-1))
        if sensor_mask is not None:
            # sensor_mask: (B, 16) bool where True = masked sensor!
            tok = torch.where(sensor_mask.unsqueeze(-1), self.mask_token.expand(B, 16, -1), tok)
            x_skip_in = (t_cal * (~sensor_mask).unsqueeze(-1).float()).reshape(B, 128) * (16.0 / (~sensor_mask).float().sum(1, keepdim=True).clamp_min(1.0))
        else:
            x_skip_in = x_cal

        tok = tok + self.pos_embed
        seq = torch.cat([
            self.task_prompt.expand(B, -1, -1),
            self.drift_prompt.expand(B, -1, -1),
            tok,
        ], dim=1)

        attn_maps = []
        for blk in self.blocks:
            seq, aw = blk(seq, return_attn=return_attn)
            if return_attn and aw is not None:
                attn_maps.append(aw)

        seq = self.norm(seq)
        h_task = seq[:, 0]
        h_drift = seq[:, 1]
        h_sens = seq[:, 2:].mean(dim=1)

        z_att = self.task_proj(torch.cat([h_task, h_sens], dim=-1))
        z_task = F.normalize(0.35 * z_att + 0.65 * self.res_skip(x_skip_in), p=2, dim=-1)
        z_drift_raw = self.drift_proj(h_drift)
        z_drift = 0.8 * z_drift_raw.mean(0, keepdim=True) + 0.2 * z_drift_raw if B > 1 else z_drift_raw

        if return_attn:
            return z_task, z_drift, attn_maps
        return z_task, z_drift

    def decode(self, z_task: torch.Tensor, z_drift: torch.Tensor | None = None):
        x_clean = F.normalize(self.clean_decoder(z_task), p=2, dim=-1)
        if z_drift is None:
            return x_clean, x_clean, torch.zeros_like(x_clean), torch.zeros_like(x_clean)
        gamma = 0.5 * torch.tanh(self.fwd_gamma(z_drift))
        beta = self.fwd_beta(z_drift)
        x_rec = F.normalize((1.0 + gamma) * x_clean + beta, p=2, dim=-1)
        return x_rec, x_clean, gamma, beta

    def apply_drift(self, x_clean: torch.Tensor, z_drift: torch.Tensor) -> torch.Tensor:
        gamma = 0.5 * torch.tanh(self.fwd_gamma(z_drift))
        beta = self.fwd_beta(z_drift)
        return F.normalize((1.0 + gamma) * x_clean + beta, p=2, dim=-1)


def _worker(args):
    batch, Xs, ys, Xt, yt, seed = args
    torch.manual_seed(seed)
    np.random.seed(seed)
    K = 6
    Xt_cal, d_nn, _, _ = build_calibrated_views(Xs, Xt)

    xs_t = torch.tensor(Xs, dtype=torch.float32)
    ys_t = torch.tensor(ys, dtype=torch.long)
    xt_c_t = torch.tensor(Xt_cal, dtype=torch.float32)
    xt_r_t = torch.tensor(Xt, dtype=torch.float32)

    model = MaskedSensorPromptAttDCAE()
    with torch.no_grad():
        _, _, Vt = torch.linalg.svd(xs_t - xs_t.mean(0, keepdim=True), full_matrices=False)
        model.res_skip.weight.copy_(Vt[:48])
        model.res_skip.bias.zero_()

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=2e-4)

    for ep in range(100):
        model.train()
        if len(xt_c_t) > 400:
            idx = torch.randperm(len(xt_c_t))[:400]
            xt_cs, xt_rs = xt_c_t[idx], xt_r_t[idx]
        else:
            xt_cs, xt_rs = xt_c_t, xt_r_t

        # Random 25% sensor masking on both Source and Unlabeled Target!
        mask_s = torch.rand(len(xs_t), 16) < 0.25
        mask_t = torch.rand(len(xt_cs), 16) < 0.25

        zs_task, zs_drift = model.encode(xs_t, xs_t, sensor_mask=mask_s)
        zt_task, zt_drift = model.encode(xt_cs, xt_rs, sensor_mask=mask_t)

        logits_s = model.head(zs_task * 6.0)
        protos_s = torch.stack([F.normalize(zs_task[ys_t == c].mean(0), p=2, dim=0) for c in range(K)])
        loss_sup = F.cross_entropy(logits_s, ys_t, label_smoothing=0.03) + 0.5 * F.cross_entropy(6.0 * (zs_task @ protos_s.T), ys_t)

        rec_s, clean_s, gs, bs = model.decode(zs_task, zs_drift)
        rec_t, clean_t, gt, bt = model.decode(zt_task, zt_drift)
        # Reconstruct FULL unmasked clean & drifted profiles from 75% visible sensors!
        loss_rec = (
            F.mse_loss(clean_s, xs_t) +
            F.mse_loss(clean_t, xt_cs) +
            F.mse_loss(rec_t, xt_rs) +
            (gs.pow(2).mean() + bs.pow(2).mean()) * 2.0
        )

        loss_orth = orthogonality_loss(torch.cat([zs_task, zt_task], 0), torch.cat([zs_drift, zt_drift], 0))

        # Cross-Domain Drift Swap Consistency (NO destructive target entropy collapse!)
        ridx = torch.randint(0, len(zt_drift), (len(xs_t),))
        zd_t_samp = zt_drift[ridx].detach()
        x_s2t = model.apply_drift(xs_t, zd_t_samp)
        zs2t_task, zs2t_drift = model.encode(xs_t, x_s2t, sensor_mask=None)
        zs_clean_unmasked, _ = model.encode(xs_t, xs_t, sensor_mask=None)
        loss_swap = (
            (1.0 - F.cosine_similarity(zs2t_task, zs_clean_unmasked.detach(), dim=-1).mean()) +
            0.5 * F.cross_entropy(model.head(zs2t_task * 6.0), ys_t, label_smoothing=0.03) +
            0.25 * F.mse_loss(zs2t_drift, zd_t_samp)
        )

        loss = loss_sup + 2.0 * loss_rec + 0.6 * loss_swap + 0.1 * loss_orth
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.inference_mode():
        zs_f, _ = model.encode(xs_t, xs_t, sensor_mask=None)
        zt_f, _ = model.encode(xt_c_t, xt_r_t, sensor_mask=None)
        p_head = F.softmax(model.head(zt_f * 6.0), dim=-1).numpy()
        zs_np, zt_np = zs_f.numpy(), zt_f.numpy()

    Z_src = np.hstack([0.6 * zs_np, 0.8 * Xs])
    Z_src /= (np.linalg.norm(Z_src, axis=1, keepdims=True) + 1e-8)
    Z_tar = np.hstack([0.6 * zt_np, 0.8 * Xt_cal])
    Z_tar /= (np.linalg.norm(Z_tar, axis=1, keepdims=True) + 1e-8)

    def _ens(X_tr_f, y_tr_l, X_te_f, use_nn_head=True):
        clf = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(X_tr_f, y_tr_l)
        sc = clf.decision_function(X_te_f)
        p_lr = np.exp((sc - sc.max(1, keepdims=True)) * 2.0)
        p_lr /= p_lr.sum(1, keepdims=True)
        sq_d = np.maximum(0.0, 2.0 - 2.0 * (X_te_f @ X_tr_f.T))
        K_mat = np.exp(-2.8 * sq_d)
        p_rbf = np.zeros((len(X_te_f), K))
        for c in range(K):
            mc = y_tr_l == c
            if mc.any():
                p_rbf[:, c] = K_mat[:, mc].mean(axis=1)
        p_rbf /= (p_rbf.sum(1, keepdims=True) + 1e-8)
        if use_nn_head:
            return 0.45 * p_lr + 0.35 * p_rbf + 0.20 * p_head
        return 0.55 * p_lr + 0.45 * p_rbf

    p0 = _ens(Z_src, ys, Z_tar, use_nn_head=True)
    p1 = manifold_graph_propagation(Z_tar, p0, k_nn=12, alpha=0.65, n_steps=10)
    cf, py = p1.max(1), p1.argmax(1)
    keep = cf >= np.quantile(cf, 0.35)
    p2 = _ens(np.vstack([Z_src, Z_tar[keep]]), np.concatenate([ys, py[keep]]), Z_tar, use_nn_head=False)
    p_final = manifold_graph_propagation(Z_tar, p2, k_nn=12, alpha=0.65, n_steps=10)
    return batch, float(accuracy_score(yt, p_final.argmax(1)))


if __name__ == '__main__':
    root = Path(__file__).resolve().parent.parent
    x_dir, y_list, _, _, _ = load_uci_clifford_tuma(root / 'data/UciData.mat', budget=0)
    tasks = [(b + 1, x_dir[0], y_list[0], x_dir[b], y_list[b], b) for b in range(1, 10)]
    with ProcessPoolExecutor(max_workers=9) as pool:
        res = list(pool.map(_worker, tasks))
    accs = [a for _, a in res]
    print("MSM-PromptAttDCAE B=0:", [round(a * 100, 2) for a in accs], f"Mean={np.mean(accs):.4%}")
