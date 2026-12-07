"""Lock runtime environment + SHA-256 hashes AND refresh Setting 2 fixed-cosine baseline under current code."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import platform
import sys
from pathlib import Path
import numpy as np
import scipy
from scipy import stats
import torch
import matplotlib
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / 'shim'))
sys.path.insert(0, str(REPO_ROOT / 'src'))

from sklearn.metrics import accuracy_score
from cd_att_dcae import load_uci_ct, train_eval_uci_cd_att_dcae

torch.set_num_threads(1)
SEEDS = [0, 1, 2, 3, 4]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _worker_s2_fixed(args):
    use_csls, seed, k, raw_s, ys, raw_t, yt = args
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
        use_csls=use_csls,
        use_proto=True,
        use_target_self_attn=True,
        use_gentle_bal=True,
        view_mode='dual',
    )
    preds = inv_map[preds_c]
    return use_csls, seed, k, float(accuracy_score(yt, preds)), len(yt)


def main():
    _, y_list, _, raw_u, _ = load_uci_ct(REPO_ROOT / 'data/UciData.mat', budget=10)
    ns = {str(b + 1): len(y_list[b]) for b in range(1, 10)}
    tot = sum(ns.values())
    abl = json.loads((REPO_ROOT / 'results/paper_suite/uci_5seed_ablations.json').read_text(encoding='utf-8'))
    print("=== EXACT UCI SETTING 1 MACRO / MICRO / F1 ===", flush=True)
    for k in ['full', 'heads_8', 'wo_csls', 'wo_proto', 'wo_virtual_std', 'wo_attention']:
        pb = abl[k]['per_batch_accuracy']
        micro = sum(pb[b] * ns[b] for b in ns) / tot
        ma, sd, f1 = abl[k]['mean_accuracy'] * 100, abl[k]['seed_sd'] * 100, abl[k]['mean_macro_f1'] * 100
        print(f"{k:18s}: Macro={ma:.2f}% ± {sd:.2f}% | Micro={micro*100:.2f}% | F1={f1:.2f}%", flush=True)

    # Refresh Setting 2 fixed-cosine baseline under current code (with identical source LOO loss + CSLS!)
    rigor_path = REPO_ROOT / 'results/paper_suite/rigor_verification.json'
    rigor = json.loads(rigor_path.read_text(encoding='utf-8'))

    with ProcessPoolExecutor(max_workers=12) as pool:
        for use_csls, key in [(True, 'fixed_cos_loo_csls_frozen')]:
            tasks = [(use_csls, s, k + 1, raw_u[k - 1], y_list[k - 1], raw_u[k], y_list[k]) for s in SEEDS for k in range(1, 10)]
            rows = []
            for _, s, k, acc, n in pool.map(_worker_s2_fixed, tasks):
                rows.append(dict(seed=s, batch=k, acc=acc, n=n))
            macro_s = [float(np.mean([r['acc'] for r in rows if r['seed'] == s])) for s in SEEDS]
            micro_s = [
                float(sum(r['acc'] * r['n'] for r in rows if r['seed'] == s) / sum(r['n'] for r in rows if r['seed'] == s))
                for s in SEEDS
            ]
            pb = {str(b): float(np.mean([r['acc'] for r in rows if r['batch'] == b])) for b in range(2, 11)}
            rigor['setting2_unseen_sequential'][key] = {
                'macro_mean_accuracy': float(np.mean(macro_s)),
                'macro_seed_sd': float(np.std(macro_s, ddof=1)),
                'per_seed_macro_accuracy': macro_s,
                'micro_mean_accuracy': float(np.mean(micro_s)),
                'micro_seed_sd': float(np.std(micro_s, ddof=1)),
                'per_seed_micro_accuracy': micro_s,
                'per_batch_accuracy': pb,
            }
            bl = [round(pb[str(b)] * 100, 1) for b in range(2, 11)]
            print(
                f"[S2 {key}] Macro={np.mean(macro_s):.4%} ± {np.std(macro_s, ddof=1):.4%} | "
                f"Micro={np.mean(micro_s):.4%} | B1->2..9->10={bl}",
                flush=True,
            )

    p_s2_csls = stats.ttest_rel(
        rigor['setting2_unseen_sequential']['cd_att_dcae_frozen']['per_seed_macro_accuracy'],
        rigor['setting2_unseen_sequential']['fixed_cos_loo_csls_frozen']['per_seed_macro_accuracy'],
    ).pvalue
    rigor['statistical_tests']['s2_frozen_ours_vs_fixed_cos_loo_csls_p'] = float(p_s2_csls)
    print(f"[S2 Updated t-test] Frozen CD-AttDCAE vs Frozen Fixed-Cos+LOO+CSLS: p = {p_s2_csls:.6f}", flush=True)
    rigor_path.write_text(json.dumps(rigor, indent=2), encoding='utf-8')

    lock = {
        'python': sys.version.split()[0],
        'platform': platform.platform(),
        'torch': torch.__version__,
        'numpy': np.__version__,
        'scipy': scipy.__version__,
        'matplotlib': matplotlib.__version__,
        'data_sha256': {
            'data/UciData.mat': sha256(REPO_ROOT / 'data/UciData.mat'),
            'data/cornData.mat': sha256(REPO_ROOT / 'data/cornData.mat'),
            'data/st_54d_features.csv': sha256(REPO_ROOT / 'data/st_54d_features.csv'),
        },
        'core_code_sha256': {
            'src/cd_att_dcae.py': sha256(REPO_ROOT / 'src/cd_att_dcae.py'),
            'src/data_utils.py': sha256(REPO_ROOT / 'src/data_utils.py'),
            'src/run_cd_att_dcae_suite.py': sha256(REPO_ROOT / 'src/run_cd_att_dcae_suite.py'),
            'src/run_factorial_and_st54d.py': sha256(REPO_ROOT / 'src/run_factorial_and_st54d.py'),
            'src/run_rigor_verification.py': sha256(REPO_ROOT / 'src/run_rigor_verification.py'),
        },
    }
    (REPO_ROOT / 'ENVIRONMENT_LOCK.json').write_text(json.dumps(lock, indent=2), encoding='utf-8')
    print("Saved ENVIRONMENT_LOCK.json and updated rigor_verification.json!", flush=True)


if __name__ == '__main__':
    main()
