"""Sync Setting 2 no-CSLS fixed-cosine baseline under current code + compute paired Cohen's d, 95% CI, and Holm-Bonferroni."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from pathlib import Path
import numpy as np
from scipy import stats
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / 'shim'))
sys.path.insert(0, str(REPO_ROOT / 'src'))

from sklearn.metrics import accuracy_score
from cd_att_dcae import load_uci_ct, train_eval_uci_cd_att_dcae

torch.set_num_threads(1)
SEEDS = [0, 1, 2, 3, 4]


def _worker_s2_nocsls(args):
    seed, k, raw_s, ys, raw_t, yt = args
    uniq = np.unique(ys)
    inv_map = uniq
    remap = {int(c): i for i, c in enumerate(uniq)}
    ys_c = np.array([remap[int(c)] for c in ys], dtype=np.int64)
    preds_c = train_eval_uci_cd_att_dcae(
        raw_s, ys_c, raw_t,
        seed=seed,
        n_heads=4,
        epochs=75,
        n_rounds=3,
        use_zgate=True,
        use_cross_attn=True,
        use_learned_attn=False,
        use_csls=False,
        use_proto=True,
        use_target_self_attn=True,
        use_gentle_bal=True,
        view_mode='dual',
    )
    preds = inv_map[preds_c]
    return seed, k, float(accuracy_score(yt, preds)), len(yt)


def paired_stats(a, b, higher_is_better=True):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = (a - b) if higher_is_better else (b - a)
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    se_d = sd_d / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_lo, ci_hi = mean_d - t_crit * se_d, mean_d + t_crit * se_d
    cohens_d = float(mean_d / sd_d) if sd_d > 1e-12 else float('inf')
    p_val = float(stats.ttest_rel(a, b).pvalue)
    return {
        'mean_diff': mean_d,
        'ci95_low': float(ci_lo),
        'ci95_high': float(ci_hi),
        'cohens_d_paired': cohens_d,
        'p_value': p_val,
    }


def holm_bonferroni(stats_dict: dict[str, dict]):
    keys = list(stats_dict.keys())
    order = sorted(keys, key=lambda k: stats_dict[k]['p_value'])
    m = len(order)
    running_max = 0.0
    for rank, k in enumerate(order):
        adj = min(1.0, stats_dict[k]['p_value'] * (m - rank))
        running_max = max(running_max, adj)
        stats_dict[k]['p_holm'] = float(running_max)
    return stats_dict


def main():
    _, y_list, _, raw_u, _ = load_uci_ct(REPO_ROOT / 'data/UciData.mat', budget=10)
    rigor_path = REPO_ROOT / 'results/paper_suite/rigor_verification.json'
    rigor = json.loads(rigor_path.read_text(encoding='utf-8'))

    # 1. Refresh S2 no-CSLS fixed-cosine under current code (with identical source LOO loss)
    tasks = [(s, k + 1, raw_u[k - 1], y_list[k - 1], raw_u[k], y_list[k]) for s in SEEDS for k in range(1, 10)]
    rows = []
    with ProcessPoolExecutor(max_workers=12) as pool:
        for s, k, acc, n in pool.map(_worker_s2_nocsls, tasks):
            rows.append(dict(seed=s, batch=k, acc=acc, n=n))

    macro_s = [float(np.mean([r['acc'] for r in rows if r['seed'] == s])) for s in SEEDS]
    micro_s = [
        float(sum(r['acc'] * r['n'] for r in rows if r['seed'] == s) / sum(r['n'] for r in rows if r['seed'] == s))
        for s in SEEDS
    ]
    pb = {str(b): float(np.mean([r['acc'] for r in rows if r['batch'] == b])) for b in range(2, 11)}
    rigor['setting2_unseen_sequential']['fixed_cos_loo_nocsls_frozen'] = {
        'macro_mean_accuracy': float(np.mean(macro_s)),
        'macro_seed_sd': float(np.std(macro_s, ddof=1)),
        'per_seed_macro_accuracy': macro_s,
        'micro_mean_accuracy': float(np.mean(micro_s)),
        'micro_seed_sd': float(np.std(micro_s, ddof=1)),
        'per_seed_micro_accuracy': micro_s,
        'per_batch_accuracy': pb,
    }
    # Remove stale pre-LOO key so no stale number remains in the primary JSON!
    rigor['setting2_unseen_sequential'].pop('fair_no_attn_frozen', None)
    rigor['statistical_tests'].pop('s2_frozen_ours_vs_fair_no_attn_p', None)

    full_s2 = rigor['setting2_unseen_sequential']['cd_att_dcae_frozen']
    p_s2_nocsls_macro = float(stats.ttest_rel(full_s2['per_seed_macro_accuracy'], macro_s).pvalue)
    p_s2_nocsls_micro = float(stats.ttest_rel(full_s2['per_seed_micro_accuracy'], micro_s).pvalue)
    p_s2_csls_micro = float(stats.ttest_rel(
        full_s2['per_seed_micro_accuracy'],
        rigor['setting2_unseen_sequential']['fixed_cos_loo_csls_frozen']['per_seed_micro_accuracy'],
    ).pvalue)

    rigor['statistical_tests']['s2_frozen_ours_vs_fixed_cos_loo_nocsls_macro_p'] = p_s2_nocsls_macro
    rigor['statistical_tests']['s2_frozen_ours_vs_fixed_cos_loo_nocsls_micro_p'] = p_s2_nocsls_micro
    rigor['statistical_tests']['s2_frozen_ours_vs_fixed_cos_loo_csls_micro_p'] = p_s2_csls_micro
    rigor_path.write_text(json.dumps(rigor, indent=2), encoding='utf-8')

    print(
        f"[S2 fixed_cos_loo_nocsls_frozen] Macro={np.mean(macro_s):.4%} ± {np.std(macro_s, ddof=1):.4%} | "
        f"Micro={np.mean(micro_s):.4%} | Macro p={p_s2_nocsls_macro:.4f}, Micro p={p_s2_nocsls_micro:.4f}",
        flush=True,
    )

    # 2. Compute paired effect sizes (Cohen's d), 95% CIs, and Holm-Bonferroni adjusted p-values
    abl = json.loads((REPO_ROOT / 'results/paper_suite/uci_5seed_ablations.json').read_text(encoding='utf-8'))
    corn_abl = json.loads((REPO_ROOT / 'results/paper_suite/corn_5seed_ablations.json').read_text(encoding='utf-8'))
    uci_base = json.loads((REPO_ROOT / 'results/uda_baselines/uci_uda_baselines.json').read_text(encoding='utf-8'))
    uci_strong = json.loads((REPO_ROOT / 'results/uda_baselines/uci_bachelor_strong_baselines.json').read_text(encoding='utf-8'))
    dcae_b2 = json.loads((REPO_ROOT / 'results/baseline_uci_dcae_cl_b2/summary.json').read_text(encoding='utf-8'))
    fac = json.loads((REPO_ROOT / 'results/paper_suite/factorial_and_st54d.json').read_text(encoding='utf-8'))

    u_full = abl['full']['per_seed_accuracy']
    primary = {
        'uci_s1_vs_dcae_b0': paired_stats(u_full, uci_base['sae_b0']['per_seed_accuracy']),
        'uci_s1_vs_dcae_cl_b2': paired_stats(u_full, dcae_b2['per_seed_accuracy']),
        'uci_s1_vs_dann': paired_stats(u_full, uci_strong['DANN']['per_seed_accuracy']),
        'uci_s1_vs_cdanlc': paired_stats(u_full, uci_strong['CDANLC']['per_seed_accuracy']),
        'uci_s1_vs_wo_virtual_std': paired_stats(u_full, abl['wo_virtual_std']['per_seed_accuracy']),
        'uci_s1_vs_fixed_cos_loo_csls': paired_stats(u_full, fac['uci_2x2_factorial']['fixed_cos_loo_csls']['per_seed_macro_accuracy']),
        'uci_s2_macro_vs_fixed_cos_loo_csls': paired_stats(
            full_s2['per_seed_macro_accuracy'],
            rigor['setting2_unseen_sequential']['fixed_cos_loo_csls_frozen']['per_seed_macro_accuracy'],
        ),
        'uci_s2_macro_vs_fixed_cos_loo_nocsls': paired_stats(full_s2['per_seed_macro_accuracy'], macro_s),
        'uci_s2_micro_vs_fixed_cos_loo_nocsls': paired_stats(full_s2['per_seed_micro_accuracy'], micro_s),
        'corn_trans_vs_ridge_only': paired_stats(
            corn_abl['full_transductive']['per_seed_rmse'],
            corn_abl['wo_attention_trans']['per_seed_rmse'],
            higher_is_better=False,
        ),
        'corn_ind_vs_ridge_only': paired_stats(
            corn_abl['full_inductive']['per_seed_rmse'],
            corn_abl['wo_attention_ind']['per_seed_rmse'],
            higher_is_better=False,
        ),
    }
    holm_bonferroni(primary)

    out_path = REPO_ROOT / 'results/paper_suite/effect_sizes_and_ci.json'
    out_path.write_text(json.dumps(primary, indent=2), encoding='utf-8')
    print("\n=== PAIRED EFFECT SIZES (COHEN'S d), 95% CI & HOLM-BONFERRONI ===", flush=True)
    for k, v in primary.items():
        print(
            f"{k:38s}: diff={v['mean_diff']:+.4f} [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] "
            f"| d={v['cohens_d_paired']:.2f} | p={v['p_value']:.5f} | p_holm={v['p_holm']:.5f}",
            flush=True,
        )


if __name__ == '__main__':
    main()
