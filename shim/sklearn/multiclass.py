import copy
import numpy as np


class OneVsRestClassifier:
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.estimators_ = []
        for c in self.classes_:
            est = copy.deepcopy(self.estimator)
            y_bin = (y == c).astype(np.int64)
            est.fit(X, y_bin)
            self.estimators_.append(est)
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.column_stack([e.decision_function(X) for e in self.estimators_])

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[scores.argmax(axis=1)]
