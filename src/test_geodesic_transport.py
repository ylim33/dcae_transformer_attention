"""Test Direct Manifold-Gated Transport vs Chronological Geodesic Transport (Zero labels, B=0)."""
import numpy as np
import scipy.io as sio
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score
from explore_uci_sota import shrinkage_coral, sensor_block_coral, manifold_label_refinement


def rbf_proto_ensemble_probs(X_tr, y_tr, X_te, C_lr=4.0, gamma=2.5):
    """Combine Linear OvR hyperplane + Nonlinear RBF Kernel / Cosine k-NN classifier."""
    clf = OneVsRestClassifier(LogisticRegression(C=C_lr)).fit(X_tr, y_tr)
    sc = clf.decision_function(X_te)
    p_lr = np.exp((sc - sc.max(1, keepdims=True)) * 2.0)
    p_lr /= p_lr.sum(1, keepdims=True)

    # Nonlinear RBF kernel similarity to all labeled source samples (handles curved concentration rays!)
    sq_d = np.maximum(0.0, 2.0 - 2.0 * (X_te @ X_tr.T))
    K_mat = np.exp(-gamma * sq_d)
    K = 6
    p_knn = np.zeros((len(X_te), K))
    for c in range(K):
        p_knn[:, c] = K_mat[:, y_tr == c].mean(axis=1)
    p_knn /= (p_knn.sum(1, keepdims=True) + 1e-8)
    return 0.55 * p_lr + 0.45 * p_knn


if __name__ == '__main__':
    u = sio.loadmat(r'.\data\UciData.mat')
    raw = list(u['data'][0])
    y = [a.ravel().astype(int) - 1 for a in u['label'][0]]

    # Signed-log Clifford-Tuma representation + Batch-1 reference z-score + L2 directional unit ray
    rlog = [np.sign(a) * np.log1p(np.abs(a)) for a in raw]
    mu0, sd0 = rlog[0].mean(0), rlog[0].std(0) + 1e-6
    zlog = [(a - mu0) / sd0 for a in rlog]
    zl2 = [a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6) for a in zlog]

    Xs, ys = zl2[0], y[0]

    # 1. Direct Mode (Batch 1 -> Batch b ONLY, B = 0)
    direct_accs = []
    for b in range(1, 10):
        Xt = zl2[b]
        d_nn = float((1.0 - (Xt @ Xs.T).max(axis=1)).mean())
        # Gate smoothly based on label-shift-invariant manifold drift!
        w_align = float(np.clip((d_nn - 0.12) / 0.14, 0.0, 1.0))
        sh_g = float(np.clip(60.0 / len(Xt), 0.02, 0.40))
        Xt_g = shrinkage_coral(Xs, Xt, shrink=sh_g)
        Xt_b = sensor_block_coral(Xs, Xt, shrink=0.08)
        Xt_cal = (1.0 - w_align) * Xt + w_align * (0.65 * Xt_g + 0.35 * Xt_b)
        Xt_cal /= (np.linalg.norm(Xt_cal, axis=1, keepdims=True) + 1e-6)

        p0 = rbf_proto_ensemble_probs(Xs, ys, Xt_cal)
        p1 = manifold_label_refinement(Xs, ys, Xt_cal, p0, k_nn=12, alpha=0.65)
        # 1 round confident self-training
        cf, py = p1.max(1), p1.argmax(1)
        keep = cf >= np.quantile(cf, 0.35)
        p2 = rbf_proto_ensemble_probs(
            np.vstack([Xs, Xt_cal[keep]]), np.concatenate([ys, py[keep]]), Xt_cal
        )
        p3 = manifold_label_refinement(Xs, ys, Xt_cal, p2, k_nn=12, alpha=0.65)
        direct_accs.append(accuracy_score(y[b], p3.argmax(1)))

    print("Direct Clifford-Manifold B=0:     ", np.round(direct_accs, 4), "Mean:", round(float(np.mean(direct_accs)), 4))

    # 2. Chronological Progressive Mode (Batch 1 -> 2 -> ... -> b, B = 0)
    # Maintain class-balanced EMA prototype bank + recent canonical samples
    bank_X = {c: Xs[ys == c].copy() for c in range(6)}
    prog_accs = []
    for b in range(1, 10):
        Xt = zl2[b]
        X_ref = np.vstack([bank_X[c] for c in range(6)])
        y_ref = np.concatenate([np.full(len(bank_X[c]), c, dtype=int) for c in range(6)])

        d_nn = float((1.0 - (Xt @ X_ref.T).max(axis=1)).mean())
        w_align = float(np.clip((d_nn - 0.11) / 0.14, 0.0, 1.0))
        sh_g = float(np.clip(60.0 / len(Xt), 0.02, 0.40))
        Xt_g = shrinkage_coral(X_ref, Xt, shrink=sh_g)
        Xt_b = sensor_block_coral(X_ref, Xt, shrink=0.08)
        Xt_cal = (1.0 - w_align) * Xt + w_align * (0.65 * Xt_g + 0.35 * Xt_b)
        Xt_cal /= (np.linalg.norm(Xt_cal, axis=1, keepdims=True) + 1e-6)

        p0 = rbf_proto_ensemble_probs(X_ref, y_ref, Xt_cal)
        p1 = manifold_label_refinement(X_ref, y_ref, Xt_cal, p0, k_nn=12, alpha=0.65)
        cf, py = p1.max(1), p1.argmax(1)
        keep = cf >= np.quantile(cf, 0.35)
        p2 = rbf_proto_ensemble_probs(
            np.vstack([X_ref, Xt_cal[keep]]), np.concatenate([y_ref, py[keep]]), Xt_cal
        )
        p3 = manifold_label_refinement(X_ref, y_ref, Xt_cal, p2, k_nn=12, alpha=0.65)
        preds = p3.argmax(1)
        confs = p3.max(1)
        prog_accs.append(accuracy_score(y[b], preds))

        # Class-balanced sliding update of raw/canonical prototypes (prevents majority-class drowning!)
        # Note: store RAW zl2[b] points (NOT over-warped Xt_cal!) for small-step progressive tracking!
        for c in range(6):
            cmask = (preds == c) & (confs >= 0.65)
            if cmask.sum() >= 10:
                idx_c = np.flatnonzero(cmask)
                top_c = idx_c[np.argsort(-confs[idx_c])[:60]]
                # Blend Batch-1 clean anchor (50%) + latest confident raw state (50%)
                bank_X[c] = np.vstack([Xs[ys == c], Xt[top_c]])

    print("Progressive Clifford-Manifold B=0:", np.round(prog_accs, 4), "Mean:", round(float(np.mean(prog_accs)), 4))
