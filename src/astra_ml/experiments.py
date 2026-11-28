"""Experiment drivers shared by the notebooks."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import metrics as M
from . import models as MD
from . import splits as S

# Fixed, moderately strong LightGBM used for the leakage studies (same config in every scenario).
LEAK_CFG = {"n_estimators": 200, "learning_rate": 0.1, "num_leaves": 63, "min_child_samples": 20,
            "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "class_weight": "none"}


def evaluate(model, X, y, groups=None, k=5):
    p = model.predict(X)
    cm = M.confusion(y, p, k)
    out = {"metrics": M.metrics_from_cm(cm), "cm": cm.tolist()}
    return out, p


def chunk_size_sweep(X, y, sizes, seeds=(0, 1), cap=60_000, cfg=LEAK_CFG, log=print):
    """Score a fixed model under chunk-grouped splits of increasing chunk size.
    size=1 is a flow-level (random, stratified) split. Train is class-capped for speed;
    the test fold is always the complete, un-subsampled fold."""
    rows = []
    for size in sizes:
        groups = S.assign_chunks(len(y), size)
        for seed in seeds:
            if size == 1:  # flow-level stratified split (no grouping)
                from sklearn.model_selection import StratifiedKFold
                tr, te = next(iter(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)))
            else:
                tr, te = S.sgkf(y, groups, 5, seed)[0]
            trc = S.capped_subsample(y, tr, cap, seed)
            t = time.time()
            m, _ = MD.fit("lgbm", cfg, X[trc], y[trc], seed)
            res, _ = evaluate(m, X[te], y[te])
            mt = res["metrics"]
            rows.append({"chunk_size": size, "seed": seed, "n_groups": int(len(np.unique(groups))),
                         "n_test": int(len(te)), "macro_f1": mt["macro_f1"], "mcc": mt["mcc"],
                         **{f"f1_{c}": mt[f"f1_{i}"] for i, c in enumerate(["benign", "bruteforce", "ddos", "dos", "portscan"])},
                         "benign_fpr": mt["benign_fpr"], "seconds": round(time.time() - t, 1)})
            log(rows[-1])
    return rows


LEAK_FULL_CFG = {"n_estimators": 100, "learning_rate": 0.2, "num_leaves": 63, "min_child_samples": 20,
                 "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "class_weight": "none"}


def leakage_scenarios(X_naive, y_naive, X_dedup, y_dedup, chunk_size=500, seed=0, done=(), log=print):
    """Same two models, same split seed, three evaluation protocols:
       A = raw rows (duplicates kept), flow-level stratified split
       B = deduplicated rows, flow-level stratified split
       C = deduplicated rows, chunk-grouped split
    Also reports how many test rows have an exact feature-vector twin in the training rows."""
    from sklearn.model_selection import StratifiedKFold
    from .data import row_hash, CLASSES

    def split(name):
        if name == "A":
            return next(iter(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y_naive)), y_naive)))
        if name == "B":
            return next(iter(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y_dedup)), y_dedup)))
        g = S.assign_chunks(len(y_dedup), chunk_size)
        return S.sgkf(y_dedup, g, 5, seed)[0]

    models = {"lgbm": ("lgbm", LEAK_FULL_CFG),
              "rf_shipped_style": ("rf", {**MD.SHIPPED_RF, "max_samples": 187_000})}
    for sc in ["A", "B", "C"]:
        X, y = (X_naive, y_naive) if sc == "A" else (X_dedup, y_dedup)
        tr, te = split(sc)
        htr, hte = row_hash(X[tr]), row_hash(X[te])
        twin = np.isin(hte, htr)
        for mname, (fam, cfg) in models.items():
            key = f"{sc}/{mname}"
            if key in done:
                continue
            t = time.time()
            m, _ = MD.fit(fam, cfg, X[tr], y[tr], seed)
            res, _ = evaluate(m, X[te], y[te])
            mt = res["metrics"]
            row = {"scenario": sc, "model": mname, "n_train": int(len(tr)), "n_test": int(len(te)),
                   "macro_f1": mt["macro_f1"], "mcc": mt["mcc"], "benign_fpr": mt["benign_fpr"],
                   **{f"f1_{c}": mt[f"f1_{i}"] for i, c in enumerate(CLASSES)},
                   **{f"recall_{c}": mt[f"recall_{i}"] for i, c in enumerate(CLASSES)},
                   "test_rows_with_exact_twin_in_train": float(twin.mean()),
                   "twin_share_per_class": {c: float(twin[y[te] == i].mean()) for i, c in enumerate(CLASSES)},
                   "test_rows_per_class": {c: int((y[te] == i).sum()) for i, c in enumerate(CLASSES)},
                   "fit_seconds": round(time.time() - t, 1)}
            log(row)


def tune_family(family, X, y, tr, val, n_trials, cap_per_class, seed, jsonl_path, log=print):
    """Random search with an identical budget for every family (resumable).

    Budget = ``n_trials`` configurations, each trained on the same class-capped subsample of the
    inner-train rows and scored (macro-F1) on the *complete* inner-validation chunks.
    Results are appended to ``jsonl_path`` after every trial so an interrupted run can resume.
    """
    import os
    done = {}
    if os.path.exists(jsonl_path):
        for line in open(jsonl_path):
            if line.strip():
                r = json.loads(line)
                if r["family"] == family:
                    done[r["trial"]] = r
    sub = S.capped_subsample(y, tr, cap_per_class, seed)
    rng = np.random.default_rng(seed + hash(family) % 1000 if False else seed)
    out = open(jsonl_path, "a")
    for i in range(n_trials):
        cfg = MD.sample_config(family, rng)          # always draw so the RNG stream is stable on resume
        if i in done:
            continue
        m, secs = MD.fit(family, cfg, X[sub], y[sub], seed + i)
        p = m.predict(X[val])
        mt = M.metrics_from_cm(M.confusion(y[val], p))
        row = {"family": family, "trial": i, "config": cfg, "val_macro_f1": mt["macro_f1"], "val_mcc": mt["mcc"],
               "val_f1_per_class": [mt[f"f1_{c}"] for c in range(5)], "val_benign_fpr": mt["benign_fpr"],
               "fit_seconds": round(secs, 1), "n_train": int(len(sub)), "n_val": int(len(val))}
        out.write(json.dumps(row) + "\n"); out.flush()
        log(f"{family} trial {i}: val macro-F1 {mt['macro_f1']:.4f} ({secs:.0f}s)")
