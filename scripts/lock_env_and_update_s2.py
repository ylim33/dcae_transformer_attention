"""Generate ENVIRONMENT_LOCK.json locking exact runtime versions and SHA-256 hashes of all data, core scripts, and shims.

For read-only verification (without modifying `ENVIRONMENT_LOCK.json`), run `python scripts/verify_env_lock.py`.
For full Setting 2 reproduction (including `Fixed-Cos+LOO+CSLS`), run `PYTHONPATH=shim:src python src/run_rigor_verification.py`.
"""
from __future__ import annotations
import hashlib
import json
import platform
import sys
from pathlib import Path
import matplotlib
import numpy as np
import scipy
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_FILES = [
    'data/UciData.mat',
    'data/cornData.mat',
    'data/st_54d_features.csv',
]

CORE_CODE_FILES = [
    'src/cd_att_dcae.py',
    'src/data_utils.py',
    'src/paired_dcae.py',
    'src/prompt_att_dcae.py',
    'src/baselines.py',
    'src/run_cd_att_dcae_suite.py',
    'src/run_factorial_and_st54d.py',
    'src/run_rigor_verification.py',
    'src/generate_paper_figures.py',
    'scripts/smoke_test.py',
    'scripts/verify_env_lock.py',
    'scripts/verify_cachefree_budgets.py',
    'tests/test_prompt_att_dcae.py',
]

SHIM_FILES = [
    'shim/sklearn/__init__.py',
    'shim/sklearn/linear_model.py',
    'shim/sklearn/metrics.py',
    'shim/sklearn/multiclass.py',
    'shim/sklearn/preprocessing.py',
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    lock = {
        'python': sys.version.split()[0],
        'platform': platform.platform(),
        'torch': torch.__version__,
        'numpy': np.__version__,
        'scipy': scipy.__version__,
        'matplotlib': matplotlib.__version__,
        'pythonpath_required': ['shim', 'src'],
        'data_sha256': {rel: sha256(REPO_ROOT / rel) for rel in DATA_FILES},
        'core_code_sha256': {rel: sha256(REPO_ROOT / rel) for rel in CORE_CODE_FILES},
        'shim_sha256': {rel: sha256(REPO_ROOT / rel) for rel in SHIM_FILES},
    }
    out_path = REPO_ROOT / 'ENVIRONMENT_LOCK.json'
    out_path.write_text(json.dumps(lock, indent=2) + '\n', encoding='utf-8')
    total = len(DATA_FILES) + len(CORE_CODE_FILES) + len(SHIM_FILES)
    print(f"Wrote ENVIRONMENT_LOCK.json ({total} tracked data/code/shim SHA-256 hashes).", flush=True)


if __name__ == '__main__':
    main()
