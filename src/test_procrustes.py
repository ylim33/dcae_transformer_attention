"""Test Spherical Orthogonal Procrustes Un-Rotation (Star-Map Alignment) on UCI (Zero labels, B=0!)."""
import numpy as np
import scipy.io as sio
import scipy.linalg as la
from sklearn.metrics import accuracy_score
from explore_uci_sota import shrinkage_coral, sensor_block_coral, manifold_label_refinement
from test_geodesic_transport import rbf_proto_ensemble_probs


def spherical_procrustes_step(Xs, ys, Xt_init, probs, shrink_id=25.0):
    """Rigid orthogonal un-rotation R in O(D) aligning confident target constellation to source prototypes."""
    K = int(ys.max()) + 1
    protos = np.array([Xs[ys == c].mean(axis=0) for c in range(K)])
    protos /= (np.linalg.norm(protos, axis=1, keepdims=True) + 1e-8)

    conf = probs.max(axis=1)
    # Power-sharpened soft target prototypes
    w = (conf ** 3)[:, None]
    target_anchors = probs @ protos  # (N_t, D)
    target_anchors /= (np.linalg.norm(target_anchors, axis=1, keepdims=True) + 1e-8)

    # Cross-covariance between Xt_init and expected source anchors, regularized toward Identity I!
    # Regularizing M = Xt^T W Y + lambda * I guarantees small, physically smooth rotation!
    M = (Xt_init * w).T @ target_anchors + shrink_id * np.eye(Xs.shape[1])
    U, _, Vt = la.svd(M, full_matrices=False)
    R = U @ Vt  # Exact orthogonal matrix R^T R = I! Preserves all intra-target angles!
    return Xt_init @ R


if __name__ == '__main__':
    u = sio.loadmat(r'.\data\UciData.mat')
    raw = list(u['data'][0])
    y = [a.ravel().astype(int) - 1 for a in u['label'][0]]

    rlog = [np.sign(a) * np.log1p(np.abs(a)) for a in raw]
    mu0, sd0 = rlog[0].mean(0), rlog[0].std(0) + 1e-6
    zlog = [(a - mu0) / sd0 for a in rlog]
    zl2 = [a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6) for a in zlog]

    Xs, ys = zl2[0], y[0]
    accs_proc = []
    for b in range(1, 10):
        Xt = zl2[b]
        d_nn = float((1.0 - (Xt @ Xs.T).max(axis=1)).mean())
        w_align = float(np.clip((d_nn - 0.12) / 0.14, 0.0, 1.0))
        sh_g = float(np.clip(60.0 / len(Xt), 0.02, 0.40))
        Xt_g = shrinkage_coral(Xs, Xt, shrink=sh_g)
        Xt_b = sensor_block_coral(Xs, Xt, shrink=0.08)
        Xt_cal = (1.0 - w_align) * Xt + w_align * (0.65 * Xt_g + 0.35 * Xt_b)
        Xt_cal /= (np.linalg.norm(Xt_cal, axis=1, keepdims=True) + 1e-6)

        # Iterative Spherical Procrustes + Manifold Refinement (3 crisp iterations)
        Xt_cur = Xt_cal.copy()
        for step in range(3):
            p0 = rbf_proto_ensemble_probs(Xs, ys, Xt_cur)
            p_ref = manifold_label_refinement(Xs, ys, Xt_cur, p0, k_nn=12, alpha=0.65)
            Xt_cur = spherical_procrustes_step(Xs, ys, Xt_cal, p_ref, shrink_id=max(15.0, 0.05 * len(Xt)))

        # Final prediction with confident self-training + manifold propagation
        cf, py = p_ref.max(1), p_ref.argmax(1)
        keep = cf >= np.quantile(cf, 0.35)
        p_final = rbf_proto_ensemble_probs(
            np.vstack([Xs, Xt_cur[keep]]), np.concatenate([ys, py[keep]]), Xt_cur
        )
        p_final = manifold_label_refinement(Xs, ys, Xt_cur, p_final, k_nn=12, alpha=0.65)
        accs_proc.append(accuracy_score(y[b], p_final.argmax(1)))

    print("Direct + Spherical Procrustes B=0:", np.round(accs_proc, 4), "Mean:", round(float(np.mean(accs_proc)), 4))
