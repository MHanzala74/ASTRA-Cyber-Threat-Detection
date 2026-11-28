"""Metrics computed from confusion matrices, with group-bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np

BENIGN = 0


def confusion(y, p, k: int = 5) -> np.ndarray:
    return np.bincount(np.asarray(y, dtype=np.int64) * k + np.asarray(p, dtype=np.int64),
                       minlength=k * k).reshape(k, k)


def cm_by_group(y, p, groups, k: int = 5):
    """(G, k, k) confusion matrices, one per group (chunk); also the group ids."""
    ug, inv = np.unique(groups, return_inverse=True)
    idx = inv.astype(np.int64) * k * k + np.asarray(y, dtype=np.int64) * k + np.asarray(p, dtype=np.int64)
    return np.bincount(idx, minlength=len(ug) * k * k).reshape(len(ug), k, k), ug


def metrics_from_cm(cm: np.ndarray) -> dict:
    """cm[i, j] = rows of true class i predicted as j."""
    cm = cm.astype(np.float64)
    k = cm.shape[0]
    tp = np.diag(cm)
    support, predicted = cm.sum(1), cm.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(predicted > 0, tp / predicted, 0.0)
        rec = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    n = cm.sum()
    # multiclass MCC (Gorodkin)
    c = tp.sum()
    cov_ytyp = c * n - (support * predicted).sum()
    cov_ypyp = n * n - (predicted * predicted).sum()
    cov_ytyt = n * n - (support * support).sum()
    mcc = cov_ytyp / np.sqrt(cov_ypyp * cov_ytyt) if cov_ypyp * cov_ytyt > 0 else 0.0
    attacks = support[1:].sum()
    out = {
        "accuracy": c / n, "macro_f1": f1.mean(), "mcc": mcc,
        "balanced_accuracy": rec.mean(),
        # benign flows flagged as any threat
        "benign_fpr": (support[BENIGN] - cm[BENIGN, BENIGN]) / support[BENIGN] if support[BENIGN] else np.nan,
        # threats flagged as *any* threat (class-agnostic detection)
        "attack_detection_rate": 1 - cm[1:, BENIGN].sum() / attacks if attacks else np.nan,
    }
    for i in range(k):
        out[f"precision_{i}"], out[f"recall_{i}"], out[f"f1_{i}"] = prec[i], rec[i], f1[i]
    return {m: float(v) for m, v in out.items()}


def group_bootstrap(cm_g: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile CIs from resampling whole groups (chunks) with replacement."""
    rng = np.random.default_rng(seed)
    g, k, _ = cm_g.shape
    flat = cm_g.reshape(g, k * k).astype(np.float64)
    draws = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, g, g), minlength=g)
        draws.append(metrics_from_cm((w @ flat).reshape(k, k)))
    keys = draws[0].keys()
    arr = {m: np.array([d[m] for d in draws]) for m in keys}
    return {m: (float(np.nanpercentile(v, 100 * alpha / 2)), float(np.nanpercentile(v, 100 * (1 - alpha / 2))))
            for m, v in arr.items()}


def fuse_rf_xgb(rf_pred: np.ndarray, xgb_pred: np.ndarray) -> np.ndarray:
    """Vectorised version of make_verdict() in app/routers/predict.py (class 0 = benign)."""
    out = rf_pred.copy()
    agree = rf_pred == xgb_pred
    out[agree] = rf_pred[agree]
    rf_b = (rf_pred == BENIGN) & ~agree
    out[rf_b] = xgb_pred[rf_b]
    xgb_b = (xgb_pred == BENIGN) & ~agree & ~rf_b
    out[xgb_b] = rf_pred[xgb_b]
    rest = ~agree & ~rf_b & ~xgb_b
    out[rest] = rf_pred[rest]
    return out


def group_bootstrap_rate(hits, groups, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Rate = sum(hits)/n with a percentile CI from resampling whole groups. Returns (rate, lo, hi, n_groups)."""
    ug, inv = np.unique(groups, return_inverse=True)
    g = len(ug)
    n = np.bincount(inv, minlength=g).astype(np.float64)
    h = np.bincount(inv, weights=np.asarray(hits, dtype=np.float64), minlength=g)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, g, g), minlength=g)
        d = w @ n
        draws.append((w @ h) / d if d > 0 else np.nan)
    return (float(h.sum() / n.sum()), float(np.nanpercentile(draws, 100 * alpha / 2)),
            float(np.nanpercentile(draws, 100 * (1 - alpha / 2))), int(g))
