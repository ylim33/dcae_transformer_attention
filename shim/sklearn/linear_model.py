import copy
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize


class Ridge:
    def __init__(self, alpha=1.0, fit_intercept=True):
        self.alpha = float(alpha)
        self.fit_intercept = fit_intercept

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        is_1d = y_arr.ndim == 1
        Y = y_arr[:, None] if is_1d else y_arr
        if self.fit_intercept:
            x_mean = X.mean(axis=0)
            y_mean = Y.mean(axis=0)
            Xc = X - x_mean
            Yc = Y - y_mean
        else:
            x_mean = np.zeros(X.shape[1], dtype=np.float64)
            y_mean = np.zeros(Y.shape[1], dtype=np.float64)
            Xc = X
            Yc = Y
        A = Xc.T @ Xc + self.alpha * np.eye(X.shape[1], dtype=np.float64)
        B = Xc.T @ Yc
        W = solve(A, B, assume_a='pos')  # (D, K)
        coef = W.T  # (K, D)
        intercept = y_mean - coef @ x_mean  # (K,)
        if is_1d:
            self.coef_ = coef[0]
            self.intercept_ = float(intercept[0]) if self.fit_intercept else 0.0
        else:
            self.coef_ = coef
            self.intercept_ = intercept if self.fit_intercept else np.zeros(Y.shape[1], dtype=np.float64)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        if self.coef_.ndim == 1:
            return X @ self.coef_ + self.intercept_
        return X @ self.coef_.T + self.intercept_


class LogisticRegression:
    """Exact L2-regularized LogisticRegression matching liblinear binary OvR objective."""

    def __init__(self, solver='liblinear', C=1.0, max_iter=2000, fit_intercept=True, intercept_scaling=1.0):
        self.solver = solver
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.fit_intercept = fit_intercept
        self.intercept_scaling = float(intercept_scaling)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).ravel()
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError(f"Invalid X/y shapes for LogisticRegression: X={X.shape}, y={y.shape}")
        if not np.all(np.isfinite(X)):
            raise ValueError("Input X contains NaN or Inf.")
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError(f"This solver needs samples of at least 2 classes in the data, but got {len(self.classes_)}.")
        if len(self.classes_) > 2:
            # Fallback OvR if called directly on multiclass
            from .multiclass import OneVsRestClassifier
            self._ovr = OneVsRestClassifier(
                LogisticRegression(solver=self.solver, C=self.C, max_iter=self.max_iter,
                                   fit_intercept=self.fit_intercept, intercept_scaling=self.intercept_scaling)
            ).fit(X, y)
            self.coef_ = np.vstack([e.coef_[0] for e in self._ovr.estimators_])
            self.intercept_ = np.array([e.intercept_[0] for e in self._ovr.estimators_])
            return self

        self._ovr = None
        y_bin = np.where(y == self.classes_[1], 1.0, -1.0)
        if self.fit_intercept:
            X_aug = np.hstack([X, np.full((len(X), 1), self.intercept_scaling, dtype=np.float64)])
        else:
            X_aug = X

        C = self.C

        def obj_and_grad(w):
            z = y_bin * (X_aug @ w)
            # Numerically stable log(1 + exp(-z))
            loss_terms = np.logaddexp(0.0, -z)
            # In liblinear, regularization is 0.5 * ||w||^2 across augmented vector whensolver='liblinear'
            # For lbfgs, intercept is unregularized
            if self.solver == 'liblinear':
                reg = 0.5 * np.dot(w, w)
                reg_grad = w.copy()
            else:
                reg = 0.5 * np.dot(w[:-1], w[:-1]) if self.fit_intercept else 0.5 * np.dot(w, w)
                reg_grad = w.copy()
                if self.fit_intercept:
                    reg_grad[-1] = 0.0
            obj = reg + C * loss_terms.sum()
            # sigmoid(-z) = 1 / (1 + exp(z))
            prob_neg = 1.0 / (1.0 + np.exp(np.clip(z, -500.0, 500.0)))
            grad = reg_grad - C * (X_aug.T @ (y_bin * prob_neg))
            return float(obj), grad

        def hessp(w, v):
            z = np.clip(y_bin * (X_aug @ w), -500.0, 500.0)
            p = 1.0 / (1.0 + np.exp(z))
            d = p * (1.0 - p)
            hv = v.copy()
            if self.solver != 'liblinear' and self.fit_intercept:
                hv[-1] = 0.0
            hv += C * (X_aug.T @ (d * (X_aug @ v)))
            return hv

        w0 = np.zeros(X_aug.shape[1], dtype=np.float64)
        res = minimize(obj_and_grad, w0, jac=True, hessp=hessp, method='Newton-CG',
                       options={'maxiter': self.max_iter, 'xtol': 1e-9})
        w_opt = res.x
        if self.fit_intercept:
            self.coef_ = w_opt[:-1][None, :]
            self.intercept_ = np.array([w_opt[-1] * self.intercept_scaling], dtype=np.float64)
        else:
            self.coef_ = w_opt[None, :]
            self.intercept_ = np.zeros(1, dtype=np.float64)
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float64)
        if getattr(self, '_ovr', None) is not None:
            return X @ self.coef_.T + self.intercept_
        return X @ self.coef_[0] + self.intercept_[0]

    def predict(self, X):
        scores = self.decision_function(X)
        if scores.ndim == 2:
            return self.classes_[scores.argmax(axis=1)]
        return np.where(scores > 0.0, self.classes_[1], self.classes_[0])
