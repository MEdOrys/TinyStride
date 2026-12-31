"""Metrics and participant-level bootstrap."""
import numpy as np


def confusion(y, p, k):
    return np.bincount(np.asarray(y) * k + np.asarray(p), minlength=k * k).reshape(k, k)


def per_class(cm):
    """Precision, recall, F1 for confusion matrices of shape (..., k, k)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    pred, true = cm.sum(-2), cm.sum(-1)
    def div(a, b):
        return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b > 0)
    return div(tp, pred), div(tp, true), div(2 * tp, pred + true)


def summary(cm):
    p, r, f = per_class(cm)
    return dict(accuracy=float(np.trace(cm) / cm.sum()), macro_f1=float(f.mean()),
                macro_precision=float(p.mean()), macro_recall=float(r.mean()))


def by_subject(y, p, g, k):
    ids = np.unique(g)
    return ids, np.stack([confusion(y[g == s], p[g == s], k) for s in ids])


def bootstrap_f1(cms, resamples, seed):
    """cms: (seeds, participants, k, k). Resample participants, average F1 over seeds.

    The same seed gives the same resamples, so differences between configurations
    computed from two calls are paired by participant.
    """
    n = cms.shape[1]
    idx = np.random.default_rng(seed).integers(0, n, (resamples, n))
    pooled = cms[:, idx].sum(2)                       # (seeds, resamples, k, k)
    return per_class(pooled)[2].mean(-1).mean(0)


def interval(draws):
    return tuple(float(v) for v in np.percentile(draws, [2.5, 97.5]))
