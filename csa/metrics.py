"""Metrics with uncertainty. Every headline number in reports/ comes with a
95% bootstrap interval, and model comparisons use a paired bootstrap on the
same resampled rows, so two models are never compared on different data.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             roc_auc_score)


def macro_f1(y, p):
    return f1_score(y, p, average="macro")


def bootstrap_ci(y, pred, metric, n=1000, seed=0, groups=None):
    """Percentile CI. If `groups` is given, whole groups (e.g. products) are
    resampled, which is the honest choice when rows inside a group are
    correlated."""
    y, pred = np.asarray(y), np.asarray(pred)
    rng = np.random.default_rng(seed)
    point = metric(y, pred)
    if groups is None:
        idx_sets = (rng.integers(0, len(y), len(y)) for _ in range(n))
    else:
        groups = np.asarray(groups)
        uniq, inv = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(inv == g) for g in range(len(uniq))]

        def gen():
            for _ in range(n):
                pick = rng.integers(0, len(uniq), len(uniq))
                yield np.concatenate([members[g] for g in pick])
        idx_sets = gen()
    stats = []
    for idx in idx_sets:
        try:
            stats.append(metric(y[idx], pred[idx]))
        except ValueError:  # a resample with one class for AUROC
            continue
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def paired_bootstrap(y, pred_a, pred_b, metric, n=1000, seed=0, groups=None):
    """Difference metric(a) - metric(b), CI, and the share of resamples where
    b is at least as good as a (a one-sided p-value style number)."""
    y, a, b = map(np.asarray, (y, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    if groups is not None:
        uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
        members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    diffs = []
    for _ in range(n):
        if groups is None:
            idx = rng.integers(0, len(y), len(y))
        else:
            idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        diffs.append(metric(y[idx], a[idx]) - metric(y[idx], b[idx]))
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(metric(y, a) - metric(y, b)), "lo": float(lo), "hi": float(hi),
            "p_b_ge_a": float((diffs <= 0).mean())}


def ece(y_true_onehot, proba, n_bins=15):
    """Expected calibration error on the top-class confidence."""
    conf = proba.max(1)
    correct = (proba.argmax(1) == y_true_onehot.argmax(1)).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    err = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(err)


def reliability_curve(y_true_onehot, proba, n_bins=10):
    conf = proba.max(1)
    correct = (proba.argmax(1) == y_true_onehot.argmax(1)).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 5:
            rows.append((float(conf[m].mean()), float(correct[m].mean()), int(m.sum())))
    return rows


def onehot(y, classes):
    idx = {c: i for i, c in enumerate(classes)}
    out = np.zeros((len(y), len(classes)))
    out[np.arange(len(y)), [idx[v] for v in y]] = 1
    return out


def summary(y, proba, classes, groups=None, n_boot=1000):
    """The standard block of numbers reported for each model."""
    y = np.asarray(y)
    classes = list(classes)
    pred = np.array(classes)[proba.argmax(1)]
    out = {
        "macro_f1": bootstrap_ci(y, pred, macro_f1, n=n_boot, groups=groups),
        "accuracy": bootstrap_ci(y, pred, accuracy_score, n=n_boot, groups=groups),
        "per_class_f1": dict(zip(classes, map(float, f1_score(y, pred, labels=classes, average=None)))),
        "ece": ece(onehot(y, classes), proba),
    }
    if "negative" in classes:
        neg = (y == "negative").astype(int)
        s = proba[:, classes.index("negative")]
        out["neg_auroc"] = bootstrap_ci(neg, s, roc_auc_score, n=n_boot, groups=groups)
        out["neg_ap"] = bootstrap_ci(neg, s, average_precision_score, n=n_boot, groups=groups)
    return out
