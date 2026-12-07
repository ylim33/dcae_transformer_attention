"""Self-contained dataset loading, protocol validation, and runtime provenance helpers."""
from __future__ import annotations
import hashlib
import platform
import sys
from pathlib import Path
import numpy as np
import scipy
from scipy.io import loadmat
from scipy.spatial.distance import cdist
import sklearn
from sklearn.preprocessing import StandardScaler
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def collect_run_metadata(extra_config: dict | None = None) -> dict:
    """Capture runtime package versions, shim usage, and dataset SHA-256 hashes for any run."""
    sk_file = getattr(sklearn, '__file__', '') or ''
    meta = {
        'python': sys.version.split()[0],
        'platform': platform.platform(),
        'torch': torch.__version__,
        'numpy': np.__version__,
        'scipy': scipy.__version__,
        'sklearn_backend': 'bundled_shim' if 'shim' in Path(sk_file).parts else getattr(sklearn, '__version__', 'installed'),
        'data_sha256': {
            rel: sha256_file(REPO_ROOT / rel)
            for rel in ('data/UciData.mat', 'data/cornData.mat', 'data/st_54d_features.csv')
            if (REPO_ROOT / rel).exists()
        },
    }
    if extra_config is not None:
        meta['config'] = extra_config
    return meta


def as_tensor(value):
    return torch.as_tensor(value, dtype=torch.float64)


def domain_rows(vector, count):
    return as_tensor(np.tile(vector, (count, 1)))


def load_uci(path: Path | str, budget: int = 10):
    if budget < 1:
        raise ValueError('Calibration budget must be positive')
    mat = loadmat(path)
    raw = list(mat['data'][0])
    labels = [a.ravel().astype(np.int64) - 1 for a in mat['label'][0]]
    scaler = StandardScaler().fit(raw[0])
    x = [as_tensor(scaler.transform(a) / 2) for a in raw]
    source = [as_tensor(scaler.transform(a[:budget]) / 2) for a in mat['Tsrc'][0]]
    target = [as_tensor(scaler.transform(a[:budget]) / 2) for a in mat['Ttar'][0]]
    masks = []
    for i, (s, t) in enumerate(zip(source, target), 1):
        distances = cdist(t.numpy(), x[i].numpy())
        source_distances = cdist(s.numpy(), x[0].numpy())
        if max(distances.min(1).max(), source_distances.min(1).max()) > 1e-7:
            raise ValueError('Calibration pairs do not match the supplied dataset')
        mask = ~np.any(distances <= 1e-7, axis=0)
        masks.append(mask)
    return x, labels, source, target, masks, scaler


def load_corn(path: Path | str):
    mat = loadmat(path)
    return list(mat['ftAll'][0]), mat['Y'], mat['trList'].astype(np.int64) - 1


def corn_split(transfer_indices, fold: int, budget: int = 7):
    if fold not in range(4) or not 1 <= budget <= len(transfer_indices):
        raise ValueError('Invalid corn fold or calibration budget')
    test = np.arange(80) % 4 == fold
    train = ~test
    selected = transfer_indices[:budget, fold]
    if np.any(selected < 0) or np.any(selected >= train.sum()):
        raise ValueError('Invalid calibration index within source training fold')
    calibration = np.flatnonzero(train)[selected]
    return train, test, calibration
