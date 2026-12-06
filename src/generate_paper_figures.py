"""Generate 6 IEEE/Elsevier Publication-Quality Figures & Statistical Tests for CD-AttDCAE."""
from __future__ import annotations
import json
import shutil
from pathlib import Path
import numpy as np
from scipy import stats
import scipy.linalg as la
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.titleweight': 'bold',
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8.5,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '--',
})

COLORS = {
    'ours': '#D55E00',
    'ours_ind': '#E69F00',
    'dcae_b0': '#7F7F7F',
    'dcae_pair': '#0072B2',
    'coral': '#009E73',
    'sa': '#56B4E9',
    'dann': '#CC79A7',
    'raw': '#999933',
    'ds': '#8C564B',
}


def save_fig(fig, out_dir: Path, artifact_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f'{stem}.png'
    pdf_path = out_dir / f'{stem}.pdf'
    fig.savefig(png_path, bbox_inches='tight', dpi=300)
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)
    if artifact_dir.exists():
        shutil.copy2(png_path, artifact_dir / f'{stem}.png')


def pca_2d(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = la.svd(Xc, full_matrices=False)
    return Xc @ Vt[:2].T


def main():
    root = Path(__file__).resolve().parent.parent
    suite_dir = root / 'results/paper_suite'
    uda_dir = root / 'results/uda_baselines'
    fig_dir = root / 'figures'
    artifact_dir = Path.home() / '.gemini/antigravity/brain/793ef6e6-3088-4348-ad95-3cd135a82b66'

    uci_abl = json.loads((suite_dir / 'uci_5seed_ablations.json').read_text(encoding='utf-8'))
    uci_bud = json.loads((suite_dir / 'uci_5seed_budgets.json').read_text(encoding='utf-8'))
    corn_abl = json.loads((suite_dir / 'corn_5seed_ablations.json').read_text(encoding='utf-8'))
    corn_bud = json.loads((suite_dir / 'corn_5seed_budgets.json').read_text(encoding='utf-8'))

    uci_base = json.loads((uda_dir / 'uci_uda_baselines.json').read_text(encoding='utf-8'))
    uci_strong = json.loads((uda_dir / 'uci_bachelor_strong_baselines.json').read_text(encoding='utf-8'))
    corn_base = json.loads((uda_dir / 'corn_uda_baselines_source-train.json').read_text(encoding='utf-8'))

    dcae_uci_b2 = json.loads((root / 'results/baseline_uci_dcae_cl_b2/summary.json').read_text(encoding='utf-8'))
    dcae_uci_b5 = json.loads((root / 'results/baseline_uci_dcae_cl_b5/summary.json').read_text(encoding='utf-8'))
    dcae_uci_b10 = json.loads((root / 'results/baseline_uci_dcae_cl_b10/summary.json').read_text(encoding='utf-8'))

    dcae_corn_b2 = json.loads((root / 'results/baseline_corn_dcae_b2_srctrain/summary.json').read_text(encoding='utf-8'))
    dcae_corn_b4 = json.loads((root / 'results/baseline_corn_dcae_b4_srctrain/summary.json').read_text(encoding='utf-8'))
    dcae_corn_b7 = json.loads((root / 'results/baseline_corn_dcae_b7_srctrain/summary.json').read_text(encoding='utf-8'))

    viz_npz = np.load(suite_dir / 'viz_artifacts.npz', allow_pickle=False)
    viz = json.loads(str(viz_npz['json_str']))

    # -----------------------------------------------------------------------
    # Figure 1: UCI 36-Month Drift Trajectory & Overall Unsupervised Benchmark
    # -----------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw={'width_ratios': [1.55, 1.0]})
    batches = [str(b) for b in range(2, 11)]
    bx = np.arange(2, 11)

    series = [
        ('DCAE (B=0 Degenerated)', [uci_base['sae_b0']['per_batch_accuracy'][b] * 100 for b in batches], COLORS['dcae_b0'], 'v--', 1.4),
        ('DCAE-CL (Paired B=2)', [dcae_uci_b2['per_batch_accuracy'][b] * 100 for b in batches], COLORS['dcae_pair'], 's-.', 1.5),
        ('CORAL (B=0)', [uci_base['coral_lr']['per_batch_accuracy'][b] * 100 for b in batches], COLORS['coral'], 'h--', 1.5),
        ('DANN (B=0)', [uci_strong['DANN']['per_batch_accuracy'][b] * 100 for b in batches], COLORS['dann'], 'd--', 1.6),
        ('CDAN (B=0)', [uci_strong['CDAN']['per_batch_accuracy'][b] * 100 for b in batches], COLORS['sa'], 'p--', 1.6),
        ('CDANLC (B=0)', [uci_strong['CDANLC']['per_batch_accuracy'][b] * 100 for b in batches], '#8C564B', '^-.', 1.8),
        ('CD-AttDCAE (Ours, B=0)', [uci_abl['full']['per_batch_accuracy'][b] * 100 for b in batches], COLORS['ours'], 'o-', 2.6),
    ]
    for label, vals, col, style, lw in series:
        ax1.plot(bx, vals, style, color=col, linewidth=lw, markersize=6, label=label)

    ax1.set_xticks(bx)
    ax1.set_xticklabels([f'B{b}' for b in range(2, 11)])
    ax1.set_xlabel('Target Chronological Batch (Months 3 to 36)')
    ax1.set_ylabel('Classification Accuracy (%)')
    ax1.set_ylim(20, 102)
    ax1.set_title('(a) Batch-Wise Drift Compensation Trajectory (Zero Calibration Pairs)')
    ax1.legend(loc='lower left', ncol=2, frameon=True, facecolor='white', framealpha=0.92)

    methods_bar = [
        ('DCAE\n(B=0)', uci_base['sae_b0']['mean_accuracy'] * 100, uci_base['sae_b0']['seed_sd'] * 100, COLORS['dcae_b0']),
        ('DCAE-CL\n(B=2)', dcae_uci_b2['mean_accuracy'] * 100, dcae_uci_b2['seed_sd'] * 100, COLORS['dcae_pair']),
        ('CORAL\n(B=0)', uci_base['coral_lr']['mean_accuracy'] * 100, 0.0, COLORS['coral']),
        ('DANN\n(B=0)', uci_strong['DANN']['mean_accuracy'] * 100, uci_strong['DANN']['seed_sd'] * 100, COLORS['dann']),
        ('CDAN\n(B=0)', uci_strong['CDAN']['mean_accuracy'] * 100, uci_strong['CDAN']['seed_sd'] * 100, COLORS['sa']),
        ('CDANLC\n(B=0)', uci_strong['CDANLC']['mean_accuracy'] * 100, uci_strong['CDANLC']['seed_sd'] * 100, '#8C564B'),
        ('CD-AttDCAE\n(Ours B=0)', uci_abl['full']['mean_accuracy'] * 100, uci_abl['full']['seed_sd'] * 100, COLORS['ours']),
    ]
    mx = np.arange(len(methods_bar))
    bars = ax2.bar(mx, [m[1] for m in methods_bar], yerr=[m[2] for m in methods_bar],
                   color=[m[3] for m in methods_bar], capsize=4, width=0.62, edgecolor='#222222', linewidth=0.8)
    for rect, m in zip(bars, methods_bar):
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + m[2] + 1.2,
                 f'{m[1]:.1f}%', ha='center', va='bottom', fontsize=8.5,
                 fontweight='bold' if 'Ours' in m[0] else 'normal')
    ax2.set_xticks(mx)
    ax2.set_xticklabels([m[0] for m in methods_bar], fontsize=8.0)
    ax2.set_ylabel('Mean Accuracy Across Batches 2–10 (%)')
    ax2.set_ylim(0, 96)
    ax2.set_title('(b) 5-Seed Mean Accuracy Comparison')
    fig.tight_layout()
    save_fig(fig, fig_dir, artifact_dir, 'fig1_uci_batch_trajectory')

    # -----------------------------------------------------------------------
    # Figure 2: Corn NIR Cross-Instrument Calibration Transfer & Parity Plots
    # -----------------------------------------------------------------------
    fig = plt.figure(figsize=(12.8, 4.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.28, 1.12], wspace=0.25)
    ax_c1 = fig.add_subplot(gs[0, 0])

    props = ['Moisture', 'Oil', 'Protein', 'Starch', 'Mean RMSE']
    px = np.arange(len(props))
    corn_comp = [
        ('DCAE (B=0)', np.mean(corn_base['sae_b0']['per_device_property_rmse'], axis=0).tolist() + [corn_base['sae_b0']['mean_rmse']], COLORS['dcae_b0']),
        ('DANN (B=0)', np.mean(corn_base['dann_b0']['per_device_property_rmse'], axis=0).tolist() + [corn_base['dann_b0']['mean_rmse']], COLORS['dann']),
        ('DS (Paired B=7)', np.mean(corn_base['ds_b7']['per_device_property_rmse'], axis=0).tolist() + [corn_base['ds_b7']['mean_rmse']], COLORS['ds']),
        ('SA (B=0)', np.mean(corn_base['sa_ridge']['per_device_property_rmse'], axis=0).tolist() + [corn_base['sa_ridge']['mean_rmse']], COLORS['sa']),
        ('Ours Inductive (B=0)', np.mean(corn_abl['full_inductive']['per_device_property_rmse'], axis=0).tolist() + [corn_abl['full_inductive']['mean_rmse']], COLORS['ours_ind']),
        ('Ours Transductive (B=0)', np.mean(corn_abl['full_transductive']['per_device_property_rmse'], axis=0).tolist() + [corn_abl['full_transductive']['mean_rmse']], COLORS['ours']),
    ]
    w_bar = 0.13
    for i, (lbl, vals, col) in enumerate(corn_comp):
        offset = (i - 2.5) * w_bar
        ax_c1.bar(px + offset, vals, width=w_bar, label=lbl, color=col, edgecolor='#222222', linewidth=0.5)

    ax_c1.set_xticks(px)
    ax_c1.set_xticklabels(props)
    ax_c1.set_ylabel('Prediction RMSE (Lower is Better)')
    ax_c1.set_ylim(0, 1.45)
    ax_c1.set_title('(a) Corn NIR Cross-Instrument RMSE (m5 → mp5, mp6)')
    ax_c1.legend(loc='upper left', ncol=2, frameon=True, facecolor='white', fontsize=7.8)

    gs_sub = gs[0, 1].subgridspec(2, 2, hspace=0.38, wspace=0.34)
    preds_s0 = np.array(viz['corn_seed0_predictions'])
    truth_c = np.array(viz['corn_targets'])
    prop_names = ['Moisture (%)', 'Oil (%)', 'Protein (%)', 'Starch (%)']
    for p_idx in range(4):
        sub_ax = fig.add_subplot(gs_sub[p_idx // 2, p_idx % 2])
        yt_p = truth_c[:, p_idx]
        yp_mp5 = preds_s0[0, :, p_idx]
        yp_mp6 = preds_s0[1, :, p_idx]
        lo = min(yt_p.min(), yp_mp5.min(), yp_mp6.min()) - 0.15
        hi = max(yt_p.max(), yp_mp5.max(), yp_mp6.max()) + 0.15
        sub_ax.plot([lo, hi], [lo, hi], 'k--', lw=1.0, alpha=0.6)
        sub_ax.scatter(yt_p, yp_mp5, s=18, alpha=0.78, color='#0072B2', label='mp5')
        sub_ax.scatter(yt_p, yp_mp6, s=18, alpha=0.78, color='#D55E00', marker='^', label='mp6')
        y_true_both = np.concatenate([yt_p, yt_p])
        y_pred_both = np.concatenate([yp_mp5, yp_mp6])
        r2 = 1.0 - np.sum((y_pred_both - y_true_both) ** 2) / np.sum((y_true_both - y_true_both.mean()) ** 2)
        rmse_p = float(np.sqrt(np.mean((y_pred_both - y_true_both) ** 2)))
        sub_ax.set_title(f'{prop_names[p_idx]} ($R^2$={r2:.3f})', fontsize=9.2)
        sub_ax.text(0.05, 0.83, f'RMSE={rmse_p:.3f}', transform=sub_ax.transAxes, fontsize=7.8,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.82, edgecolor='#CCCCCC'))
        if p_idx == 0:
            sub_ax.legend(loc='lower right', fontsize=7.2)
        sub_ax.tick_params(labelsize=7.5)

    save_fig(fig, fig_dir, artifact_dir, 'fig2_corn_instrument_transfer')

    # -----------------------------------------------------------------------
    # Figure 3: Calibration Sample Budget Curves (B = 0 -> Full on UCI & Corn)
    # -----------------------------------------------------------------------
    fig, (ax_b1, ax_b2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    b_uci = [0, 2, 5, 10]
    dcae_u_means = [
        uci_base['sae_b0']['mean_accuracy'] * 100,
        dcae_uci_b2['mean_accuracy'] * 100,
        dcae_uci_b5['mean_accuracy'] * 100,
        dcae_uci_b10['mean_accuracy'] * 100,
    ]
    dcae_u_sds = [
        uci_base['sae_b0']['seed_sd'] * 100,
        dcae_uci_b2['seed_sd'] * 100,
        dcae_uci_b5['seed_sd'] * 100,
        dcae_uci_b10['seed_sd'] * 100,
    ]
    ours_u_means = [uci_bud[str(b)]['mean_accuracy'] * 100 for b in b_uci]
    ours_u_sds = [uci_bud[str(b)]['seed_sd'] * 100 for b in b_uci]

    ax_b1.errorbar(b_uci, ours_u_means, yerr=ours_u_sds, fmt='o-', color=COLORS['ours'], lw=2.5, capsize=4, markersize=7, label='CD-AttDCAE (Ours)')
    ax_b1.errorbar(b_uci, dcae_u_means, yerr=dcae_u_sds, fmt='s--', color=COLORS['dcae_pair'], lw=2.0, capsize=4, markersize=6.5, label='Original DCAE-CL (Yan & Zhang)')
    ax_b1.axhline(uci_strong['CDANLC']['mean_accuracy'] * 100, color='#8C564B', ls=':', lw=1.7, label='Strongest Adv. UDA: CDANLC (B=0)')
    ax_b1.set_xticks(b_uci)
    ax_b1.set_xlabel('Paired Calibration Samples per Batch (Budget $B$)')
    ax_b1.set_ylabel('Mean Classification Accuracy (%) ↑')
    ax_b1.set_ylim(38, 98)
    ax_b1.set_title('(a) UCI E-Nose Accuracy vs. Calibration Budget')
    ax_b1.legend(loc='lower right', frameon=True, facecolor='white')

    b_corn = [0, 2, 4, 7]
    dcae_c_means = [
        corn_base['sae_b0']['mean_rmse'],
        dcae_corn_b2['mean_rmse'],
        dcae_corn_b4['mean_rmse'],
        dcae_corn_b7['mean_rmse'],
    ]
    dcae_c_sds = [
        corn_base['sae_b0']['seed_sd'],
        dcae_corn_b2['seed_sd'],
        dcae_corn_b4['seed_sd'],
        dcae_corn_b7['seed_sd'],
    ]
    ours_c_means = [corn_bud[str(b)]['mean_rmse'] for b in b_corn]
    ours_c_sds = [corn_bud[str(b)]['seed_sd'] for b in b_corn]

    ax_b2.errorbar(b_corn, ours_c_means, yerr=ours_c_sds, fmt='o-', color=COLORS['ours'], lw=2.5, capsize=4, markersize=7, label='CD-AttDCAE (Ours)')
    ax_b2.errorbar(b_corn, dcae_c_means, yerr=dcae_c_sds, fmt='s--', color=COLORS['dcae_pair'], lw=2.0, capsize=4, markersize=6.5, label='Original DCAE (Yan & Zhang)')
    ax_b2.axhline(corn_base['sa_ridge']['mean_rmse'], color=COLORS['sa'], ls=':', lw=1.6, label='Unsupervised SA (B=0)')
    ax_b2.set_xticks(b_corn)
    ax_b2.set_xlabel('Paired Transfer Standards (Budget $B$)')
    ax_b2.set_ylabel('4-Property Mean RMSE ↓')
    ax_b2.set_ylim(0.16, 1.36)
    ax_b2.set_title('(b) Corn NIR RMSE vs. Calibration Standard Budget')
    ax_b2.legend(loc='upper right', frameon=True, facecolor='white')

    fig.tight_layout()
    save_fig(fig, fig_dir, artifact_dir, 'fig3_calibration_budget_curves')

    # -----------------------------------------------------------------------
    # Figure 4: 5-Seed Ablation Study on UCI and Corn (B = 0)
    # -----------------------------------------------------------------------
    fig, (ax_a1, ax_a2) = plt.subplots(1, 2, figsize=(12.6, 4.3))

    u_abl_items = [
        ('Full CD-AttDCAE (Ours)', 'full'),
        ('w/o Prototype Alignment', 'wo_proto'),
        ('w/o CSLS Hubness Scaling', 'wo_csls'),
        ('w/o Virtual-Std Calibration', 'wo_virtual_std'),
        ('Single View: Amplitude Only', 'single_amp_only'),
        ('Single View: Ray Only', 'single_ray_only'),
        ('w/o All Attention (DCAE+LR)', 'wo_attention'),
        ('w/o Source z-Score Gate', 'wo_zscore_gate'),
    ]
    uy = np.arange(len(u_abl_items))[::-1]
    u_vals = [uci_abl[k]['mean_accuracy'] * 100 for _, k in u_abl_items]
    u_sds = [uci_abl[k]['seed_sd'] * 100 for _, k in u_abl_items]
    u_cols = [COLORS['ours'] if i == 0 else '#4E79A7' for i in range(len(u_abl_items))]
    bars_u = ax_a1.barh(uy, u_vals, xerr=u_sds, color=u_cols, capsize=3, height=0.60, edgecolor='#222222', linewidth=0.7)
    for rect, val, sd in zip(bars_u, u_vals, u_sds):
        ax_a1.text(val + sd + 0.5, rect.get_y() + rect.get_height() / 2, f'{val:.2f}%', va='center', fontsize=8.5,
                   fontweight='bold' if val == max(u_vals) else 'normal')
    ax_a1.set_yticks(uy)
    ax_a1.set_yticklabels([lbl for lbl, _ in u_abl_items])
    ax_a1.set_xlim(50, max(u_vals) + 7.5)
    ax_a1.set_xlabel('UCI Mean Accuracy (%) ↑')
    ax_a1.set_title('(a) UCI E-Nose Component Ablations (B=0, 5 Seeds)')

    c_abl_items = [
        ('Full CD-AttDCAE (Transductive)', 'full_transductive'),
        ('w/o Cross-Attention (Trans.)', 'wo_attention_trans'),
        ('Full CD-AttDCAE (Inductive)', 'full_inductive'),
        ('w/o Cross-Attention (Ind.)', 'wo_attention_ind'),
        ('w/o Subspace Bridge', 'wo_subspace_bridge'),
    ]
    cy = np.arange(len(c_abl_items))[::-1]
    c_vals = [corn_abl[k]['mean_rmse'] for _, k in c_abl_items]
    c_sds = [corn_abl[k]['seed_sd'] for _, k in c_abl_items]
    c_cols = [COLORS['ours'] if i in (0, 2) else '#59A14F' for i in range(len(c_abl_items))]
    bars_c = ax_a2.barh(cy, c_vals, xerr=c_sds, color=c_cols, capsize=3, height=0.56, edgecolor='#222222', linewidth=0.7)
    for rect, val, sd in zip(bars_c, c_vals, c_sds):
        ax_a2.text(val + sd + 0.01, rect.get_y() + rect.get_height() / 2, f'{val:.4f}', va='center', fontsize=8.5)
    ax_a2.set_yticks(cy)
    ax_a2.set_yticklabels([lbl for lbl, _ in c_abl_items])
    ax_a2.set_xlim(0.16, max(c_vals) + 0.16)
    ax_a2.set_xlabel('Corn 4-Property Mean RMSE ↓')
    ax_a2.set_title('(b) Corn NIR Ablations & Inductive Check (B=0, 5 Seeds)')

    fig.tight_layout()
    save_fig(fig, fig_dir, artifact_dir, 'fig4_ablation_study')

    # -----------------------------------------------------------------------
    # Figure 5: Cross-Domain Attention Maps & Multi-Head Sensitivity Analysis
    # -----------------------------------------------------------------------
    fig, (ax_h1, ax_h2, ax_h3) = plt.subplots(1, 3, figsize=(13.6, 4.2))
    gas_short = ['Eth', 'Ethy', 'Amm', 'Acet', 'Aceto', 'Tolu']

    att_b2 = np.array(viz['uci_cls_attn']['2']) * 100.0
    att_b8 = np.array(viz['uci_cls_attn']['8']) * 100.0

    for ax_h, mat_a, title in [(ax_h1, att_b2, '(a) Cross-Domain Attention (B2 → Source)'),
                               (ax_h2, att_b8, '(b) Cross-Domain Attention (B8 → Source)')]:
        im = ax_h.imshow(mat_a, cmap='YlOrRd', vmin=0, vmax=100)
        ax_h.grid(False)
        for r in range(6):
            for c in range(6):
                v = mat_a[r, c]
                ax_h.text(c, r, f'{v:.0f}', ha='center', va='center',
                          color='white' if v > 50 else '#222222', fontsize=8)
        ax_h.set_xticks(range(6))
        ax_h.set_xticklabels(gas_short, fontsize=8)
        ax_h.set_yticks(range(6))
        ax_h.set_yticklabels(gas_short, fontsize=8)
        ax_h.set_xlabel('Source Memory Gas Class')
        ax_h.set_ylabel('Target Predicted Gas Class')
        ax_h.set_title(title)
        plt.colorbar(im, ax=ax_h, fraction=0.046, pad=0.04)

    # Panel (c): Multi-Head Sensitivity (n_heads = 1, 2, 4, 8)
    heads = [1, 2, 4, 8]
    u_h_keys = ['heads_1', 'heads_2', 'full', 'heads_8']
    c_h_keys = ['heads_1', 'heads_2', 'full_transductive', 'heads_8']
    u_hm = [uci_abl[k]['mean_accuracy'] * 100 for k in u_h_keys]
    u_hs = [uci_abl[k]['seed_sd'] * 100 for k in u_h_keys]
    c_hm = [corn_abl[k]['mean_rmse'] for k in c_h_keys]
    c_hs = [corn_abl[k]['seed_sd'] for k in c_h_keys]

    ax_h3_r = ax_h3.twinx()
    l1 = ax_h3.errorbar(heads, u_hm, yerr=u_hs, fmt='o-', color=COLORS['ours'], lw=2.2, capsize=4, label='UCI Accuracy (%) ↑')
    l2 = ax_h3_r.errorbar(heads, c_hm, yerr=c_hs, fmt='s--', color=COLORS['dcae_pair'], lw=2.2, capsize=4, label='Corn RMSE ↓')
    ax_h3.set_xticks(heads)
    ax_h3.set_xlabel('Number of Cross-Attention Heads ($M$)')
    ax_h3.set_ylabel('UCI Mean Accuracy (%)', color=COLORS['ours'])
    ax_h3_r.set_ylabel('Corn Mean RMSE', color=COLORS['dcae_pair'])
    ax_h3.set_ylim(75, 85)
    ax_h3_r.set_ylim(0.195, 0.212)
    ax_h3.set_title('(c) Attention Head Sensitivity (5 Seeds)')
    ax_h3_r.spines['top'].set_visible(False)
    lines = [l1, l2]
    ax_h3.legend(lines, [l.get_label() for l in lines], loc='lower right', fontsize=8)

    fig.tight_layout()
    save_fig(fig, fig_dir, artifact_dir, 'fig5_attention_and_sensitivity')

    # -----------------------------------------------------------------------
    # Figure 6: Feature Subspace Alignment & Confusion Matrix (Batch 5 / Batch 6)
    # -----------------------------------------------------------------------
    fig, (ax_f1, ax_f2, ax_f3) = plt.subplots(1, 3, figsize=(13.5, 4.2))
    gas_names = ['Ethanol', 'Ethylene', 'Ammonia', 'Acetaldehyde', 'Acetone', 'Toluene']
    gas_cols = ['#E41A1C', '#377EB8', '#4DAF4A', '#984EA3', '#FF7F00', '#A65628']

    Xs_raw, Xt_raw = np.arcsinh(viz_npz['raw_b1']), np.arcsinh(viz_npz['raw_b6'])
    Xs_att, Xt_att = viz_npz['hs_b6'], viz_npz['ht_b6']
    ys, yt = viz_npz['y_b1'], viz_npz['y_b6']

    rng = np.random.default_rng(0)
    idx_sub = rng.choice(len(Xt_raw), size=min(450, len(Xt_raw)), replace=False)

    raw_2d = pca_2d(np.vstack([Xs_raw, Xt_raw[idx_sub]]))
    s_r2d, t_r2d = raw_2d[:len(Xs_raw)], raw_2d[len(Xs_raw):]
    att_2d = pca_2d(np.vstack([Xs_att, Xt_att[idx_sub]]))
    s_a2d, t_a2d = att_2d[:len(Xs_att)], att_2d[len(Xs_att):]

    for c in range(6):
        ax_f1.scatter(s_r2d[ys == c, 0], s_r2d[ys == c, 1], s=18, c=gas_cols[c], alpha=0.75, marker='o', label=gas_names[c])
        ax_f1.scatter(t_r2d[yt[idx_sub] == c, 0], t_r2d[yt[idx_sub] == c, 1], s=22, c=gas_cols[c], alpha=0.40, marker='x')
    ax_f1.set_title('(a) Uncalibrated Feature Space (Source ○, Target ×)')
    ax_f1.set_xlabel('PC 1')
    ax_f1.set_ylabel('PC 2')
    ax_f1.legend(loc='best', fontsize=7.2, ncol=2)

    for c in range(6):
        ax_f2.scatter(s_a2d[ys == c, 0], s_a2d[ys == c, 1], s=18, c=gas_cols[c], alpha=0.75, marker='o')
        ax_f2.scatter(t_a2d[yt[idx_sub] == c, 0], t_a2d[yt[idx_sub] == c, 1], s=22, c=gas_cols[c], alpha=0.55, marker='^')
    ax_f2.set_title('(b) CD-AttDCAE Latent Space (B=0, Aligned Clusters)')
    ax_f2.set_xlabel('PC 1')
    ax_f2.set_ylabel('PC 2')

    cm = np.array(viz['uci_b6_cm'], dtype=np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
    im_cm = ax_f3.imshow(cm_norm, cmap='Blues', vmin=0, vmax=100)
    ax_f3.grid(False)
    for r in range(6):
        for c in range(6):
            val = cm_norm[r, c]
            ax_f3.text(c, r, f'{val:.0f}', ha='center', va='center',
                       color='white' if val > 50 else '#222222', fontsize=8)
    ax_f3.set_xticks(range(6))
    ax_f3.set_xticklabels(gas_short, fontsize=8)
    ax_f3.set_yticks(range(6))
    ax_f3.set_yticklabels(gas_short, fontsize=8)
    ax_f3.set_xlabel('Predicted Gas')
    ax_f3.set_ylabel('True Gas')
    ax_f3.set_title('(c) Target Batch 6 Confusion Matrix (%)')
    plt.colorbar(im_cm, ax=ax_f3, fraction=0.046, pad=0.04)

    fig.tight_layout()
    save_fig(fig, fig_dir, artifact_dir, 'fig6_feature_space_alignment')

    # Formal Paired Statistical Tests (5 Seeds)
    stat_tests = {}
    u_ours = np.array(uci_abl['full']['per_seed_accuracy'])
    u_wo_att = np.array(uci_abl['wo_attention']['per_seed_accuracy'])
    u_wo_vstd = np.array(uci_abl['wo_virtual_std']['per_seed_accuracy'])
    u_sae = np.array(uci_base['sae_b0']['per_seed_accuracy'])
    u_dann = np.array(uci_strong['DANN']['per_seed_accuracy'])
    u_cdanlc = np.array(uci_strong['CDANLC']['per_seed_accuracy'])
    u_dcae_b2 = np.array(dcae_uci_b2['per_seed_accuracy'])

    stat_tests['uci_vs_dcae_b0_ttest_p'] = float(stats.ttest_rel(u_ours, u_sae).pvalue)
    stat_tests['uci_vs_dann_b0_ttest_p'] = float(stats.ttest_rel(u_ours, u_dann).pvalue)
    stat_tests['uci_vs_cdanlc_b0_ttest_p'] = float(stats.ttest_rel(u_ours, u_cdanlc).pvalue)
    stat_tests['uci_b0_vs_dcae_b2_ttest_p'] = float(stats.ttest_rel(u_ours, u_dcae_b2).pvalue)
    stat_tests['uci_full_vs_wo_attention_ttest_p'] = float(stats.ttest_rel(u_ours, u_wo_att).pvalue)
    stat_tests['uci_full_vs_wo_virtual_std_ttest_p'] = float(stats.ttest_rel(u_ours, u_wo_vstd).pvalue)

    c_tr = np.array(corn_abl['full_transductive']['per_seed_rmse'])
    c_tr_wo = np.array(corn_abl['wo_attention_trans']['per_seed_rmse'])
    c_in = np.array(corn_abl['full_inductive']['per_seed_rmse'])
    c_in_wo = np.array(corn_abl['wo_attention_ind']['per_seed_rmse'])
    c_sae = np.array(corn_base['sae_b0']['per_seed_rmse'])
    c_dann = np.array(corn_base['dann_b0']['per_seed_rmse'])

    stat_tests['corn_vs_dcae_b0_ttest_p'] = float(stats.ttest_rel(c_tr, c_sae).pvalue)
    stat_tests['corn_vs_dann_b0_ttest_p'] = float(stats.ttest_rel(c_tr, c_dann).pvalue)
    stat_tests['corn_trans_vs_wo_attention_ttest_p'] = float(stats.ttest_rel(c_tr, c_tr_wo).pvalue)
    stat_tests['corn_ind_vs_wo_attention_ttest_p'] = float(stats.ttest_rel(c_in, c_in_wo).pvalue)

    (suite_dir / 'statistical_tests.json').write_text(json.dumps(stat_tests, indent=2), encoding='utf-8')
    print("Generated all 6 publication-quality figures & statistical tests!", flush=True)


if __name__ == '__main__':
    main()
