"""Fast hypothesis test: Prior-Reweighted Alignment + Chronological Stepping-Stone Bridge (ZERO target labels!)."""
import numpy as np
import scipy.linalg as la
from pathlib import Path
from dcae.data import load_uci
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score


def weighted_coral_map(Xs, Xt, ws=None, reg=0.02, strength=1.0):
    if ws is None:
        ws = np.ones(len(Xs)) / len(Xs)
    else:
        ws = ws / ws.sum()
    ms = (Xs * ws[:, None]).sum(axis=0, keepdims=True)
    mt = Xt.mean(axis=0, keepdims=True)
    Xs_c = Xs - ms
    Xt_c = Xt - mt
    d = Xs.shape[1]
    Cs = (Xs_c * ws[:, None]).T @ Xs_c + reg * np.eye(d)
    Ct = (Xt_c.T @ Xt_c) / max(len(Xt) - 1, 1) + reg * np.eye(d)

    es, Us = la.eigh(Cs)
    et, Ut = la.eigh(Ct)
    es = np.maximum(es, 1e-6)
    et = np.maximum(et, 1e-6)
    # Map Xt -> Xs canonical frame! (So classifier stays in clean Master frame!)
    Ct_inv_sqrt = (Ut * (et ** -0.5)) @ Ut.T
    Cs_sqrt = (Us * (es ** 0.5)) @ Us.T
    T = (1.0 - strength) * np.eye(d) + strength * (Ct_inv_sqrt @ Cs_sqrt)
    Xt_in_s = Xt_c @ T + ms
    return Xt_in_s


def feat_transform(x_np):
    xa = np.arcsinh(x_np)
    xl2 = xa / (np.linalg.norm(xa, axis=1, keepdims=True) + 1e-6)
    # Cross-sensor contrast across 16 sensors x 8 features
    xr = xa.reshape(-1, 16, 8)
    xm = xr.mean(axis=1, keepdims=True)
    xs = xr.std(axis=1, keepdims=True) + 1e-4
    xc = ((xr - xm) / xs).reshape(-1, 128) * 0.15
    return np.hstack([xl2, xc])


if __name__ == '__main__':
    x, y, _, _, _, _ = load_uci(Path(r'.\data\UciData.mat'))
    F_all = [feat_transform(v.numpy()) for v in x]
    K = 6

    # Test 1: Direct Prior-Aware Iterative Alignment (Batch 1 -> Batch b, B=0)
    Xs = F_all[0]
    ys = y[0]
    pi_s = np.bincount(ys, minlength=K) / len(ys)
    clf_s = OneVsRestClassifier(LogisticRegression(C=3.0)).fit(Xs, ys)

    direct_accs = []
    for b in range(1, 10):
        Xt = F_all[b]
        # Measure unsupervised drift discrepancy in feature space to set adaptive strength
        drift_dist = np.linalg.norm(Xt.mean(0) - Xs.mean(0))
        strength = float(np.clip(drift_dist / 0.35, 0.25, 1.0))

        ws = None
        for it in range(4):
            Xt_cal = weighted_coral_map(Xs, Xt, ws=ws, reg=0.03, strength=strength)
            scores = clf_s.decision_function(Xt_cal)
            # Softmax temperature probabilities
            e_sc = np.exp((scores - scores.max(1, keepdims=True)) * 2.0)
            probs = e_sc / e_sc.sum(1, keepdims=True)
            pi_t = probs.mean(axis=0)
            ratio = np.clip(pi_t / pi_s, 0.03, 4.0)
            ws = ratio[ys]

        # Final Bayes prior-adjusted prediction
        prior_adj = np.clip(pi_t / pi_s, 0.05, 3.0) ** 0.5
        preds = (probs * prior_adj[None, :]).argmax(axis=1)
        acc = accuracy_score(y[b], preds)
        direct_accs.append(acc)
    print("Direct Prior-Aware B=0:", np.round(direct_accs, 4), "Mean:", round(float(np.mean(direct_accs)), 4))

    # Test 2: Chronological Progressive Unsupervised Adaptation (1 -> 2 -> ... -> 10, B=0)
    pool_X = [Xs]
    pool_y = [ys]
    pool_w = [np.ones(len(ys))]
    prog_accs = []
    for b in range(1, 10):
        Xt = F_all[b]
        # Anchor against most recent adapted batches (sliding temporal window!)
        X_ref = np.vstack([Xs, *pool_X[-2:]]) if len(pool_X) > 1 else Xs
        y_ref = np.concatenate([ys, *pool_y[-2:]]) if len(pool_y) > 1 else ys
        w_Base = np.concatenate([np.ones(len(ys)), *[w * 0.8 for w in pool_w[-2:]]]) if len(pool_w) > 1 else np.ones(len(ys))
        pi_ref = np.array([w_Base[y_ref == c].sum() for c in range(K)])
        pi_ref = np.maximum(pi_ref / pi_ref.sum(), 1e-4)

        clf_ref = OneVsRestClassifier(LogisticRegression(C=3.0)).fit(X_ref, y_ref)
        drift_dist = np.linalg.norm(Xt.mean(0) - X_ref.mean(0))
        strength = float(np.clip(drift_dist / 0.30, 0.20, 1.0))

        ws = w_Base.copy()
        for it in range(4):
            Xt_cal = weighted_coral_map(X_ref, Xt, ws=ws, reg=0.03, strength=strength)
            scores = clf_ref.decision_function(Xt_cal)
            e_sc = np.exp((scores - scores.max(1, keepdims=True)) * 2.0)
            probs = e_sc / e_sc.sum(1, keepdims=True)
            pi_t = probs.mean(axis=0)
            ratio = np.clip(pi_t / pi_ref, 0.03, 4.0)
            ws = w_Base * ratio[y_ref]

        prior_adj = np.clip(pi_t / pi_ref, 0.05, 3.0) ** 0.5
        adj_probs = probs * prior_adj[None, :]
        adj_probs /= adj_probs.sum(1, keepdims=True)
        preds = adj_probs.argmax(axis=1)
        confs = adj_probs.max(axis=1)
        acc = accuracy_score(y[b], preds)
        prog_accs.append(acc)

        # Store calibrated Xt_cal (already mapped to canonical Master space!!) for progressive stepping stone!
        keep = confs >= 0.60
        if keep.sum() >= 25:
            pool_X.append(Xt_cal[keep])
            pool_y.append(preds[keep])
            pool_w.append(confs[keep])
    print("Progressive Prior-Aware B=0:", np.round(prog_accs, 4), "Mean:", round(float(np.mean(prog_accs)), 4))
