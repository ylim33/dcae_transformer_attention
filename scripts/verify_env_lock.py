"""Read-only verification of ENVIRONMENT_LOCK.json checksums and runtime package versions.

Never modifies any file on disk. Exits with code 0 if all data, core source, and shim
SHA-256 hashes match `ENVIRONMENT_LOCK.json` (with `--strict-versions` also enforcing
exact Python/PyTorch/NumPy/SciPy/Matplotlib string match).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
import matplotlib
import numpy as np
import scipy
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_lock(lock_path: Path, strict_versions: bool = False) -> tuple[bool, list[str]]:
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    errors: list[str] = []

    for section in ('data_sha256', 'core_code_sha256', 'shim_sha256'):
        for rel, expected in lock.get(section, {}).items():
            fpath = REPO_ROOT / rel
            if not fpath.exists():
                errors.append(f"[MISSING] {rel}")
                continue
            actual = sha256_file(fpath)
            if actual != expected:
                errors.append(f"[SHA256 MISMATCH] {rel}: expected {expected[:12]}..., got {actual[:12]}...")

    runtime = {
        'python': sys.version.split()[0],
        'torch': torch.__version__,
        'numpy': np.__version__,
        'scipy': scipy.__version__,
        'matplotlib': matplotlib.__version__,
    }
    for pkg, actual_v in runtime.items():
        expected_v = lock.get(pkg)
        if expected_v and actual_v != expected_v:
            msg = f"[VERSION DIFF] {pkg}: locked={expected_v}, current={actual_v}"
            if strict_versions:
                errors.append(msg)
            else:
                print(f"  NOTE: {msg}", flush=True)

    return len(errors) == 0, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict-versions', action='store_true', help='Fail if package versions differ from lock')
    args = parser.parse_args()

    lock_path = REPO_ROOT / 'ENVIRONMENT_LOCK.json'
    ok, errors = verify_lock(lock_path, strict_versions=args.strict_versions)
    if not ok:
        for e in errors:
            print(e, file=sys.stderr)
        sys.exit(1)

    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    n_files = sum(len(lock.get(s, {})) for s in ('data_sha256', 'core_code_sha256', 'shim_sha256'))
    print(f"PASS: All {n_files} SHA-256 checksums in ENVIRONMENT_LOCK.json verified (read-only).", flush=True)


if __name__ == '__main__':
    main()
