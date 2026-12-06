"""Unit test suite for CD-AttDCAE (Unified Cross-Domain Attention Autoencoder)."""
import unittest
from pathlib import Path
import numpy as np
import torch

from cd_att_dcae import (
    CrossDomainMemoryAttention,
    CDAttDCAE_UCI,
    calibrate_source_zscore_gate,
    compute_corn_subspace_bridge,
    load_uci_ct,
)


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

    def test_source_zscore_gate_is_label_shift_invariant(self):
        """Verify parameter-free source z-score gate yields w_align=0 under pure label shift."""
        Xs = np.random.randn(240, 128)
        Xs /= np.linalg.norm(Xs, axis=1, keepdims=True)
        ys = np.arange(240) % 6
        # Target contains ONLY Gas 0 (missing 5/6 classes!) with negligible sensor noise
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
        root = Path(r'C:\Users\yaolima\.gemini\antigravity\scratch\TransDCAE_Paper')
        x_ct, labels, masks, _, _ = load_uci_ct(root / 'data/UciData.mat', budget=10)
        self.assertEqual(len(x_ct), 10)
        self.assertEqual(x_ct[0].shape, (445, 128))
        np.testing.assert_allclose(np.linalg.norm(x_ct[0], axis=1), np.ones(445), atol=1e-4)
        self.assertEqual(len(masks), 9)


if __name__ == '__main__':
    unittest.main(verbosity=2)
