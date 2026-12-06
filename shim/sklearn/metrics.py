import numpy as np


def _validate_1d_pair(y_true, y_pred):
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.ndim != 1 or yp.ndim != 1:
        yt = yt.ravel()
        yp = yp.ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Found input variables with inconsistent numbers of samples: {yt.shape} vs {yp.shape}")
    if len(yt) == 0:
        raise ValueError("Cannot compute metric on empty arrays.")
    return yt, yp


def accuracy_score(y_true, y_pred):
    y_true, y_pred = _validate_1d_pair(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, labels=None):
    y_true, y_pred = _validate_1d_pair(y_true, y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels)
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if t in label_to_idx and p in label_to_idx:
            cm[label_to_idx[t], label_to_idx[p]] += 1
    return cm


def f1_score(y_true, y_pred, average='macro'):
    cm = confusion_matrix(y_true, y_pred)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    f1_per_class = np.where(denom > 0, 2 * tp / denom, 0.0)
    if average == 'macro':
        return float(np.mean(f1_per_class))
    return f1_per_class
