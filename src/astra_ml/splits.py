"""Chunk-grouped, class-stratified splits.

CICFlowMeter flows from one attack burst are strongly correlated, and the file keeps flows in
capture order. A flow-level random split therefore puts near-copies of a test flow in the
training set. We keep contiguous blocks of rows ("chunks") together: every chunk goes wholly
to train or wholly to test. No timestamps or IPs exist in this release, so row order after
cleaning is the only available time proxy.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def assign_chunks(n_rows: int, chunk_size: int) -> np.ndarray:
    return (np.arange(n_rows) // chunk_size).astype(np.int32)


def group_counts(y: np.ndarray, groups: np.ndarray, classes: list[str]) -> list[dict]:
    """Per class: rows, number of distinct chunks containing it, rows per chunk (median/max)."""
    out = []
    for c, name in enumerate(classes):
        g = groups[y == c]
        u, cnt = np.unique(g, return_counts=True)
        out.append({"class": name, "rows": int(len(g)), "chunks": int(len(u)),
                    "median_rows_per_chunk": float(np.median(cnt)), "max_rows_per_chunk": int(cnt.max())})
    return out


def sgkf(y, groups, n_splits, seed):
    return list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                .split(np.zeros(len(y)), y, groups))


def outer_inner(y: np.ndarray, groups: np.ndarray, seed: int = 42, n_outer: int = 5, n_inner: int = 4) -> dict:
    """Final test = one outer fold (~20% of chunks). Dev = the rest, split again into
    inner-train / inner-val (val ~25% of dev) for tuning and model selection."""
    dev, test = sgkf(y, groups, n_outer, seed)[0]
    sub = sgkf(y[dev], groups[dev], n_inner, seed + 1)[0]
    tr, val = dev[sub[0]], dev[sub[1]]
    return {"dev": dev, "test": test, "tr": tr, "val": val}


def capped_subsample(y: np.ndarray, idx: np.ndarray, cap_per_class: int, seed: int) -> np.ndarray:
    """Keep at most ``cap_per_class`` randomly chosen rows per class from ``idx`` (tuning budget)."""
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y[idx]):
        ii = idx[y[idx] == c]
        keep.append(ii if len(ii) <= cap_per_class else rng.choice(ii, cap_per_class, replace=False))
    return np.sort(np.concatenate(keep))
