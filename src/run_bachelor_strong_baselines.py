"""Evaluate exact strong adversarial baselines (DANN, DANNLC, CDAN, CDANLC) from user's bachelor thesis on UciData.mat (5 seeds)."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import numpy as np
import scipy.io as sio
import torch
from sklearn.metrics import accuracy_score

BACHELOR_DIR = Path(r'C:\Users\yaolima\.gemini\antigravity\scratch\TransDCAE_Paper\repos\ylim33_bachelor_da\ylim33-bachelor_thesis_domain_adaptation-bed6446\uci_training\dann_cdan_lc')
sys.path.insert(0, str(BACHELOR_DIR))

from loaddataset import preprocess
from params import Config
from train import train

torch.set_num_threads(1)
ROOT = Path(r'C:\Users\yaolima\.gemini\antigravity\scratch\TransDCAE_Paper')
SEEDS = [0, 1, 2, 3, 4]


def _worker(args):
    method, seed, batch, raw_s, ys, raw_t, yt = args
    cfg = Config()
    xs_t, xt_t = preprocess(raw_s, [raw_s, raw_t])
    ys_t = torch.from_numpy(ys.astype(np.int64))
    model, _ = train(method, xs_t, ys_t, xt_t, cfg, seed)
    model.eval()
    with torch.inference_mode():
        preds = model(xt_t).argmax(dim=1).numpy()
    return method, seed, batch, float(accuracy_score(yt, preds))


if __name__ == '__main__':
    mat = sio.loadmat(ROOT / 'data/UciData.mat')
    raw = list(mat['data'][0])
    labels = [a.ravel().astype(np.int64) - 1 for a in mat['label'][0]]

    methods = ('DANN', 'DANNLC', 'CDAN', 'CDANLC')
    tasks = [
        (m, s, b + 1, raw[0], labels[0], raw[b], labels[b])
        for m in methods for s in SEEDS for b in range(1, 10)
    ]
    rows = {m: [] for m in methods}
    with ProcessPoolExecutor(max_workers=10) as pool:
        for m, s, b, acc in pool.map(_worker, tasks):
            rows[m].append(dict(seed=s, batch=b, acc=acc))

    summary = {}
    for m in methods:
        s_means = [float(np.mean([r['acc'] for r in rows[m] if r['seed'] == s])) for s in SEEDS]
        per_b = {str(b): float(np.mean([r['acc'] for r in rows[m] if r['batch'] == b])) for b in range(2, 11)}
        summary[m] = {
            'mean_accuracy': float(np.mean(s_means)),
            'seed_sd': float(np.std(s_means, ddof=1)),
            'per_seed_accuracy': s_means,
            'per_batch_accuracy': per_b,
        }
        b_list = [round(per_b[str(b)] * 100, 1) for b in range(2, 11)]
        print(f"[Bachelor {m:6s} B=0] Mean = {summary[m]['mean_accuracy']:.4%} ± {summary[m]['seed_sd']:.4%} | B2..10={b_list}", flush=True)

    out_path = ROOT / 'results/uda_baselines/uci_bachelor_strong_baselines.json'
    out_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
