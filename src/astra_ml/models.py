"""Model families, random-search spaces and fit helpers (scikit-learn / XGBoost / LightGBM).

Every family gets the same tuning protocol (see notebooks/honest_eval/04_*): the same number
of random-search trials, the same class-capped training subsample and the same validation chunks.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

TREE_FAMILIES = ["rf", "xgb", "lgbm"]  # ExtraTrees was dropped for compute (same inductive bias as RF)
FAMILIES = ["lr"] + TREE_FAMILIES


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def class_weights(y: np.ndarray, mode: str, k: int = 5) -> np.ndarray:
    """Per-sample weights from a class-weighting mode, normalised to mean 1."""
    n = np.bincount(y, minlength=k).astype(np.float64)
    n[n == 0] = 1
    w = {"none": np.ones(k), "sqrt": np.sqrt(n.sum() / (k * n)), "balanced": n.sum() / (k * n)}[mode]
    sw = w[y]
    return (sw / sw.mean()).astype(np.float32)


def _loguniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def sample_config(family: str, rng: np.random.Generator) -> dict:
    ch = lambda xs: xs[int(rng.integers(len(xs)))]
    cw = ch(["none", "sqrt", "balanced"])
    if family == "lr":
        return {"C": _loguniform(rng, 1e-3, 1e2), "class_weight": cw}
    if family in ("rf", "et"):
        return {"n_estimators": ch([100, 200]), "max_depth": ch([None, 16, 24]),
                "min_samples_leaf": ch([1, 2, 5]), "max_features": ch(["sqrt", 0.3, 0.5]),
                "class_weight": cw}
    if family == "xgb":
        return {"n_estimators": ch([100, 200, 300]), "learning_rate": _loguniform(rng, 0.03, 0.3),
                "max_depth": ch([4, 6, 8]), "subsample": ch([0.6, 0.8, 1.0]),
                "colsample_bytree": ch([0.5, 0.8, 1.0]), "min_child_weight": ch([1, 5, 10]),
                "reg_lambda": ch([1.0, 5.0, 10.0]), "class_weight": cw}
    if family == "lgbm":
        return {"n_estimators": ch([100, 200, 300]), "learning_rate": _loguniform(rng, 0.03, 0.3),
                "num_leaves": ch([15, 31, 63, 127]), "min_child_samples": ch([10, 20, 50, 100]),
                "subsample": ch([0.6, 0.8, 1.0]), "colsample_bytree": ch([0.5, 0.8, 1.0]),
                "reg_lambda": ch([0.0, 1.0, 5.0, 10.0]), "class_weight": cw}
    raise ValueError(family)


def build(family: str, cfg: dict, seed: int = 0):
    cfg = {k: v for k, v in cfg.items() if k != "class_weight"}
    if family == "lr":
        return make_pipeline(FunctionTransformer(signed_log1p), StandardScaler(),
                             LogisticRegression(C=cfg["C"], max_iter=300, n_jobs=1))
    if family == "rf":
        return RandomForestClassifier(random_state=seed, n_jobs=1, **cfg)
    if family == "et":
        return ExtraTreesClassifier(random_state=seed, n_jobs=1, **cfg)
    if family == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(objective="multi:softprob", tree_method="hist", n_jobs=1, random_state=seed, **cfg)
    if family == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(objective="multiclass", n_jobs=1, random_state=seed, verbose=-1,
                              subsample_freq=1, **cfg)
    raise ValueError(family)


def fit(family: str, cfg: dict, X, y, seed: int = 0):
    """Fit one model; returns (model, fit_seconds)."""
    m = build(family, cfg, seed)
    sw = class_weights(np.asarray(y), cfg.get("class_weight", "none"))
    t = time.time()
    if family == "lr":
        m.fit(X, y, logisticregression__sample_weight=sw)
    else:
        m.fit(X, y, sample_weight=sw)
    return m, time.time() - t


# Fixed configs reproducing the hyper-parameters of the *shipped* artifacts (read from the pickles).
SHIPPED_RF = {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": "balanced"}
SHIPPED_XGB = {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.8,
               "min_child_weight": 1, "reg_lambda": 1.0, "class_weight": "none"}
