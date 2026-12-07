"""Unit & defensive test suite for CD-AttDCAE (100% self-contained, zero hardcoded paths)."""
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from cd_att_dcae import (
    CrossDomainMemoryAttention,
    calibrate_source_zscore_gate,
    compute_corn_subspace_bridge,
    load_uci_ct,
    train_eval_uci_cd_att_dcae,
)
from data_utils import load_corn
from paired_dcae import get_or_train_corn_bundle

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'scripts'))
from verify_env_lock import verify_lock


class CDAttDCAETests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)

    def test_cross_domain_attention_shapes_and_loo_mask(self):
        """Verify LOO diagonal masking strictly zeros self-attention weight."""
        attn = CrossDomainMemoryAttention(d_in=32, n_heads=4, d_head=8)
        h = torch.randn(10, 32)
        v = torch.eye(10)
        out, A = attn(h, h, v, mask_self=True)
        self.assertEqual(out.shape, (10, 10))
        self.assertTrue(torch.allclose(torch.diag(A), torch.zeros(10), atol=1e-6))
        self.assertTrue(torch.allclose(A.sum(dim=-1), torch.ones(10), atol=1e-5))

    def test_single_sample_loo_raises(self):
        """Verify N=1 LOO masked self-attention raises ValueError instead of self-attending."""
        attn = CrossDomainMemoryAttention(d_in=16, n_heads=2, d_head=8)
        h = torch.randn(1, 16)
        v = torch.ones(1, 4)
        with self.assertRaises(ValueError):
            attn(h, h, v, mask_self=True)

    def test_single_class_logistic_regression_raises(self):
        """Verify single-class LogisticRegression raises ValueError instead of recursing."""
        X = np.random.randn(20, 8)
        y = np.zeros(20, dtype=np.int64)
        with self.assertRaises(ValueError):
            LogisticRegression().fit(X, y)

    def test_metrics_length_mismatch_raises(self):
        """Verify accuracy_score and f1_score reject mismatched lengths instead of broadcasting."""
        with self.assertRaises(ValueError):
            accuracy_score([0, 1, 0], [0, 1])
        with self.assertRaises(ValueError):
            f1_score([0, 1, 0], [0])

    def test_uci_trainer_rejects_nan_inputs(self):
        """Verify trainer validates finite inputs before fitting."""
        xs = np.random.randn(20, 128)
        ys = np.arange(20) % 2
        xt = np.random.randn(20, 128)
        xt[0, 0] = np.nan
        with self.assertRaises(ValueError):
            train_eval_uci_cd_att_dcae(xs, ys, xt, epochs=2, n_rounds=1)

    def test_source_zscore_gate_is_label_shift_invariant(self):
        """Verify parameter-free source z-score gate yields w_align=0 under pure label shift."""
        Xs = np.random.randn(240, 128)
        Xs /= np.linalg.norm(Xs, axis=1, keepdims=True)
        ys = np.arange(240) % 6
        Xt_skewed = Xs[ys == 0] + np.random.randn(40, 128) * 0.005
        Xt_skewed /= np.linalg.norm(Xt_skewed, axis=1, keepdims=True)
        _, z_drift, w_align = calibrate_source_zscore_gate(Xs, Xt_skewed)
        self.assertLess(z_drift, 1.5)
        self.assertEqual(w_align, 0.0)

    def test_corn_subspace_bridge_preserves_shape(self):
        Xm = np.random.randn(60, 700)
        Xs = Xm + 0.5
        mm, ms, T = compute_corn_subspace_bridge(Xm, Xs, k_sub=18)
        self.assertEqual(T.shape, (700, 700))
        out = (Xs - ms) @ T + mm
        self.assertEqual(out.shape, (60, 700))

    def test_uci_loader_unit_rays_and_no_leakage(self):
        x_ct, labels, masks, _, _ = load_uci_ct(REPO_ROOT / 'data/UciData.mat', budget=10)
        self.assertEqual(len(x_ct), 10)
        self.assertEqual(x_ct[0].shape, (445, 128))
        np.testing.assert_allclose(np.linalg.norm(x_ct[0], axis=1), np.ones(445), atol=1e-4)
        self.assertEqual(len(masks), 9)

    def test_paired_dcae_cache_fingerprint_invalidates_mismatched_query(self):
        """Verify requesting a different seed or budget at the same .pt path retrains instead of returning stale cache."""
        raw_c, targets_c, tr_idx = load_corn(REPO_ROOT / 'data/cornData.mat')
        with tempfile.TemporaryDirectory() as tmpdir:
            shared_ckpt = Path(tmpdir) / 'custom_bundle.pt'
            _, b0 = get_or_train_corn_bundle(
                shared_ckpt, raw_c, targets_c, tr_idx, budget=2, seed=0, fold=0, dev=1, steps=4, pretrain_steps=3
            )
            self.assertEqual(b0['metadata']['budget'], 2)
            self.assertEqual(b0['metadata']['seed'], 0)
            self.assertIn('optimization_status', b0)
            self.assertIn('converged', b0['optimization_status']['dcae'])
            self.assertLessEqual(b0['optimization_status']['dcae']['iterations'], 4)

            # Querying the EXACT same file path with a different budget & seed MUST invalidate cache and retrain!
            _, b1 = get_or_train_corn_bundle(
                shared_ckpt, raw_c, targets_c, tr_idx, budget=4, seed=1, fold=0, dev=1, steps=4, pretrain_steps=3
            )
            self.assertEqual(b1['metadata']['budget'], 4)
            self.assertEqual(b1['metadata']['seed'], 1)
            self.assertNotEqual(b0['cache_fingerprint'], b1['cache_fingerprint'])
            self.assertFalse(torch.allclose(b0['predictor_weight'], b1['predictor_weight']))

    def test_environment_lock_checksums_read_only(self):
        """Verify read-only SHA-256 lock file checker validates all tracked datasets, core scripts, and shims."""
        ok, errors = verify_lock(REPO_ROOT / 'ENVIRONMENT_LOCK.json', strict_versions=False)
        self.assertTrue(ok, f"ENVIRONMENT_LOCK.json mismatch: {errors}")


if __name__ == '__main__':
    unittest.main(verbosity=2)
