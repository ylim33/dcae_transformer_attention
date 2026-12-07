"""Systematic exploration of leak-free Unsupervised Drift Compensation mechanisms on UCI (B=0)."""
import numpy as np
import scipy.linalg as la
from scipy.spatial.distance import cdist
from pathlib import Path
from dcae.data import load_uci
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score


def shrinkage_coral(Xs, Xt, shrink=0.15):
    """Ledoit-Wolf style shrinkage CORAL mapping Xt -> Xs canonical space."""
    ms = Xs.mean(axis=0, keepdims=True)
    mt = Xt.mean(axis=0, keepdims=True)
    Xs_c = Xs - ms
    Xt_c = Xt - mt
    d = Xs.shape[1]
    Cs = (Xs_c.T @ Xs_c) / max(len(Xs) - 1, 1)
    Ct = (Xt_c.T @ Xt_c) / max(len(Xt) - 1, 1)
    # Shrink toward scaled identity trace(C)/d * I (crucial when N_t is small like B4=161, B8=294!)
    Cs = (1 - shrink) * Cs + shrink * (np.trace(Cs) / d) * np.eye(d)
    Ct = (1 - shrink) * Ct + shrink * (np.trace(Ct) / d) * np.eye(d)

    es, Us = la.eigh(Cs)
    et, Ut = la.eigh(Ct)
    Ct_inv_sqrt = (Ut * (np.maximum(et, 1e-6) ** -0.5)) @ Ut.T
    Cs_sqrt = (Us * (np.maximum(es, 1e-6) ** 0.5)) @ Us.T
    return (Xt_c @ Ct_inv_sqrt @ Cs_sqrt) + ms


def sensor_block_coral(Xs, Xt, shrink=0.10):
    """Physics-informed Sensor-wise Block CORAL (16 sensors x 8 features each) + Global Subspace."""
    Xt_out = np.zeros_like(Xt)
    for s in range(16):
        sl = slice(s * 8, (s + 1) * 8)
        Xt_out[:, sl] = shrinkage_coral(Xs[:, sl], Xt[:, sl], shrink=shrink)
    return Xt_out


def manifold_label_refinement(Z_tr, y_tr, Z_te, init_probs, k_nn=15, alpha=0.6, n_steps=10):
    """Unsupervised k-NN Graph Laplacian smoothness refinement on target manifold (SHOT/LP-style)."""
    # Cosine similarity graph on target samples
    Z_te_n = Z_te / (np.linalg.norm(Z_te, axis=1, keepdims=True) + 1e-8)
    sim = Z_te_n @ Z_te_n.T
    np.fill_diagonal(sim, -1.0)
    N = len(Z_te)
    W = np.zeros((N, N), dtype=np.float64)
    k = min(k_nn, N - 1)
    topk_idx = np.argpartition(-sim, k, axis=1)[:, :k]
    rows = np.arange(N)[:, None]
    vals = np.maximum(sim[rows, topk_idx], 0.0) ** 2
    W[rows, topk_idx] = vals
    W = 0.5 * (W + W.T)
    deg_inv_sqrt = 1.0 / np.sqrt(W.sum(axis=1) + 1e-8)
    S = (W * deg_inv_sqrt[:, None]) * deg_inv_sqrt[None, :]

    F_mat = init_probs.copy()
    for _ in range(n_steps):
        F_mat = alpha * (S @ F_mat) + (1.0 - alpha) * init_probs
        F_mat = F_mat / (F_mat.sum(axis=1, keepdims=True) + 1e-8)
    return F_mat


if __name__ == '__main__':
    x, y, _, _, _, _ = load_uci(Path(r'.\data\UciData.mat'))
    xa = [np.arcsinh(v.numpy()) for v in x]
    xl2 = [v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6) for v in xa]

    Xs, ys = xl2[0], y[0]
    clf = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(Xs, ys)

    # 1. Adaptive Shrinkage CORAL (shrink scales inversely with N_t!)
    accs_sc, accs_sbc, accs_lp, accs_prog = [], [], [], []
    for b in range(1, 10):
        Xt = xl2[b]
        # Smaller batches (B4=161, B5=197, B8=294) automatically get stronger shrinkage!
        adaptive_shrink = float(np.clip(80.0 / len(Xt), 0.04, 0.45))
        Xt_sc = shrinkage_coral(Xs, Xt, shrink=adaptive_shrink)
        accs_sc.append(accuracy_score(y[b], clf.predict(Xt_sc)))

        Xt_sb = sensor_block_coral(Xs, Xt, shrink=0.10)
        Xt_blend = 0.6 * Xt_sc + 0.4 * Xt_sb
        sc = clf.decision_function(Xt_blend)
        probs = np.exp((sc - sc.max(1, keepdims=True)) * 2.0)
        probs /= probs.sum(1, keepdims=True)
        accs_sbc.append(accuracy_score(y[b], probs.argmax(1)))

        # Manifold Graph Refinement + Iterative Self-Training
        ref_probs = manifold_label_refinement(Xs, ys, Xt_blend, probs, k_nn=12, alpha=0.65)
        conf = ref_probs.max(1)
        py = ref_probs.argmax(1)
        keep = conf >= np.quantile(conf, 0.35)
        clf_st = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(
            np.vstack([Xs, Xt_blend[keep]]), np.concatenate([ys, py[keep]])
        )
        sc2 = clf_st.decision_function(Xt_blend)
        probs2 = np.exp((sc2 - sc2.max(1, keepdims=True)) * 2.0)
        probs2 /= probs2.sum(1, keepdims=True)
        ref_probs2 = manifold_label_refinement(Xs, ys, Xt_blend, probs2, k_nn=12, alpha=0.65)
        accs_lp.append(accuracy_score(y[b], ref_probs2.argmax(1)))

    print("1. Adaptive-Shrink CORAL:", np.round(accs_sc, 4), "Mean:", round(float(np.mean(accs_sc)), 4))
    print("2. + Sensor-Block Blend: ", np.round(accs_sbc, 4), "Mean:", round(float(np.mean(accs_sbc)), 4))
    print("3. + Manifold SelfTrain: ", np.round(accs_lp, 4), "Mean:", round(float(np.mean(accs_lp)), 4))

    # 4. Chronological Progressive Adaptation (Batch 1 -> 2 -> ... -> 10)
    # Note: In sequential deployment, drift between Batch b-1 and Batch b is MUCH smaller than 1 -> b!
    X_prev = Xs.copy()
    y_prev = ys.copy()
    # Map each batch sequentially to the previous batch's canonical frame!
    X_canon_history = [Xs]
    y_canon_history = [ys]
    w_canon_history = [np.ones(len(ys))]

    for b in range(1, 10):
        Xt = xl2[b]
        # Incremental transport: map Batch b -> recent canonical pool (Xs + last 2 canonical batches)
        X_anchor = np.vstack([Xs, *X_canon_history[-2:]]) if len(X_canon_history) > 1 else Xs
        y_anchor = np.concatenate([ys, *y_canon_history[-2:]]) if len(y_canon_history) > 1 else ys
        adaptive_shrink = float(np.clip(80.0 / len(Xt), 0.04, 0.45))
        Xt_sc = shrinkage_coral(X_anchor, Xt, shrink=adaptive_shrink)
        Xt_sb = sensor_block_coral(X_anchor, Xt, shrink=0.10)
        Xt_cal = 0.65 * Xt_sc + 0.35 * Xt_sb

        clf_p = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(X_anchor, y_anchor)
        sc = clf_p.decision_function(Xt_cal)
        probs = np.exp((sc - sc.max(1, keepdims=True)) * 2.0)
        probs /= probs.sum(1, keepdims=True)
        ref_probs = manifold_label_refinement(X_anchor, y_anchor, Xt_cal, probs, k_nn=12, alpha=0.65)

        conf = ref_probs.max(1)
        py = ref_probs.argmax(1)
        keep = conf >= np.quantile(conf, 0.30)
        clf_p2 = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(
            np.vstack([X_anchor, Xt_cal[keep]]), np.concatenate([y_anchor, py[keep]])
        )
        sc2 = clf_p2.decision_function(Xt_cal)
        probs2 = np.exp((sc2 - sc2.max(1, keepdims=True)) * 2.0)
        probs2 /= probs2.sum(1, keepdims=True)
        ref_probs2 = manifold_label_refinement(X_anchor, y_anchor, Xt_cal, probs2, k_nn=12, alpha=0.65)
        preds = ref_probs2.argmax(1)
        confs2 = ref_probs2.max(1)
        accs_prog.append(accuracy_score(y[b], preds))

        keep2 = confs2 >= 0.65
        if keep2.sum() >= 30:
            # Subsample up to 500 high-confidence canonical points so anchor stays balanced with Batch 1
            idx_k = np.flatnonzero(keep2)
            if len(idx_k) > 500:
                top_order = np.argsort(-confs2[idx_k])[:500]
                idx_k = idx_k[top_order]
            X_canon_history.append(Xt_cal[idx_k])
            y_canon_history.append(preds[idx_k])
            w_canon_history.append(confs2[idx_k])

    print("4. Progressive Manifold: ", np.round(accs_prog, 4), "Mean:", round(float(np.mean(accs_prog)), 4))
