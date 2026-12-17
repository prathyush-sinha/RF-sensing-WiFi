"""The paper's classifier: a linear (softmax) model on the 33 features (Sec. 4.2.4).

Training data is balanced by random oversampling, as in the paper. A prediction for an
activity period is the mean of the class probabilities of its repetitions.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_baseline(C: float = 1.0):
    """Standardize, then multinomial logistic regression (inverse L2 strength C)."""
    try:                                   # scikit-learn >= 1.10 names it alpha = 1 / C
        clf = LogisticRegression(alpha=1.0 / C, max_iter=5000)
    except TypeError:
        clf = LogisticRegression(C=C, max_iter=5000)
    return make_pipeline(StandardScaler(), clf)


def oversample(X, y, rng):
    """Repeat random rows of the smaller classes until all classes have the same count."""
    classes, counts = np.unique(y, return_counts=True)
    idx = [np.flatnonzero(y == c) for c in classes]
    idx = [np.concatenate([i, rng.choice(i, counts.max() - len(i))]) for i in idx]
    idx = np.concatenate(idx)
    return X[idx], y[idx]


def fuse(proba, keys):
    """Mean probability per key (activity period). Returns (unique keys, fused proba)."""
    uk, inv = np.unique(keys, return_inverse=True)
    out = np.zeros((len(uk), proba.shape[1]))
    np.add.at(out, inv, proba)
    return uk, out / np.bincount(inv)[:, None]


def first_per_key(values, keys, uk):
    pos = {k: i for i, k in enumerate(keys)}
    return np.asarray([values[pos[k]] for k in uk])


def group_folds(y, groups, n_splits: int, seed: int = 0):
    """Folds that hold out whole clips, with every class in every training fold.

    ``n_splits`` is reduced to the smallest number of clips per class (a class
    needs at least one clip left for training). Raises if that is below 2.
    """
    per_class = [len(np.unique(groups[y == c])) for c in np.unique(y)]
    n_splits = min(n_splits, min(per_class))
    if n_splits < 2:
        raise ValueError(f"need at least 2 clips per class for cross-validation, got {dict(zip(np.unique(y), per_class))}")
    folds = list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(y, y, groups))
    for tr, _ in folds:
        missing = set(np.unique(y)) - set(np.unique(y[tr]))
        if missing:
            raise ValueError(f"a training fold has no clips of {sorted(missing)}")
    return folds


def grouped_cv(X, y, groups, keys, n_splits: int = 5, C: float = 1.0, seed: int = 0):
    """Cross-validation with whole clips held out. Returns a dict of results."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    folds = group_folds(y, groups, n_splits, seed)
    n_splits = len(folds)
    pred_rep = np.empty(len(y), dtype=object)
    proba_all = np.zeros((len(y), len(classes)))
    for tr, te in folds:
        Xtr, ytr = oversample(X[tr], y[tr], rng)
        model = make_baseline(C).fit(Xtr, ytr)
        p = np.zeros((len(te), len(classes)))
        p[:, np.searchsorted(classes, model.classes_)] = model.predict_proba(X[te])
        proba_all[te] = p
        pred_rep[te] = classes[p.argmax(1)]
    uk, fp = fuse(proba_all, keys)
    y_period = first_per_key(y, keys, uk)
    pred_period = classes[fp.argmax(1)]
    return {
        "classes": classes,
        "rep_acc": float(np.mean(pred_rep == y)),
        "period_acc": float(np.mean(pred_period == y_period)),
        "rep_confusion": confusion_matrix(y, pred_rep.astype(str), labels=classes),
        "period_confusion": confusion_matrix(y_period, pred_period, labels=classes),
        "n_reps": len(y), "n_periods": len(uk), "n_splits": n_splits,
    }
