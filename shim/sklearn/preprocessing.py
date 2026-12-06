import numpy as np


class StandardScaler:
    def __init__(self, with_mean=True, with_std=True):
        self.with_mean = with_mean
        self.with_std = with_std

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0) if self.with_mean else np.zeros(X.shape[1], dtype=np.float64)
        self.var_ = X.var(axis=0) if self.with_std else np.ones(X.shape[1], dtype=np.float64)
        std = np.sqrt(self.var_)
        self.scale_ = np.where(std == 0.0, 1.0, std) if self.with_std else np.ones(X.shape[1], dtype=np.float64)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def inverse_transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return X * self.scale_ + self.mean_
