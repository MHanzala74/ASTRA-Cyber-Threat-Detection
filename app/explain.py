"""
ASTRA — Explainable detection (TreeSHAP)

ASTRA explains a verdict with the feature contributions that the tree libraries compute
themselves, so no extra dependency is needed:

    xgb_shipped_cfg : XGBoost  `pred_contribs=True`
    lgbm_tuned      : LightGBM `pred_contrib=True`

For a target class c the contributions satisfy  base + sum(contributions) = class margin
(log-odds), and softmax over the per-class margins reproduces `predict_proba`
(both checked in tests/test_explain.py), so the explanation describes the model itself,
not a surrogate.

rf_shipped_cfg and fusion_shipped_cfg are NOT explainable here: `NotExplainable` is raised.

The explanation is canonicalised and hashed (keccak256). The hash is part of the audit
record, so the record commits to *why* the decision was made.
"""

from __future__ import annotations

import numpy as np
import xgboost as xgb

from app.hashing import keccak_hex
from app.models import CLASSES, EXPECTED_COLS, MODEL_SPECS, model_registry

_ROUND = 4


class NotExplainable(Exception):
    """The chosen model has no exact feature-contribution method in ASTRA."""


def _contributions(model_id: str, X_scaled: np.ndarray) -> np.ndarray:
    """Per-class contributions of one row, shape (n_classes, n_features + 1); last column = bias."""
    est = model_registry.estimator(model_id)
    family = MODEL_SPECS[model_id].family
    if family == "xgb":
        c = est.get_booster().predict(xgb.DMatrix(X_scaled), pred_contribs=True, validate_features=False)
        return c[0]
    if family == "lgbm":
        c = est.predict(X_scaled, pred_contrib=True)  # (1, n_classes * (n_features + 1)), class-major
        return np.asarray(c).reshape(len(CLASSES), len(EXPECTED_COLS) + 1)
    raise NotExplainable(model_id)


def explain_flow(model_id: str, X_raw: np.ndarray, X_scaled: np.ndarray, target_label: str, top_k: int = 8) -> dict:
    """
    Explain one flow for `target_label` (normally the verdict).

    Args:
        X_raw:    (1, 51) unscaled feature values (shown to the analyst)
        X_scaled: (1, 51) scaled values actually fed to the model
    Raises NotExplainable for models without an explanation method.
    """
    spec = MODEL_SPECS[model_id]
    if not spec.explainable:
        raise NotExplainable(model_id)

    cls = CLASSES.index(target_label)
    contribs = _contributions(model_id, X_scaled)
    row = contribs[cls]
    phi, base = row[:-1], float(row[-1])

    order = np.argsort(-np.abs(phi))[:top_k]
    top = [{
        "feature":      EXPECTED_COLS[i],
        "value":        round(float(X_raw[0, i]), _ROUND),
        "scaled_value": round(float(X_scaled[0, i]), _ROUND),
        "contribution": round(float(phi[i]), _ROUND),
        "direction":    "supports" if phi[i] > 0 else "opposes",
    } for i in order]

    margins = contribs.sum(axis=-1)
    probs = np.exp(margins - margins.max())
    probs /= probs.sum()

    explanation = {
        "method":            spec.explanation_method,
        "model_id":          model_id,
        "target_class":      target_label,
        "base_value":        round(base, _ROUND),
        "class_margin":      round(float(margins[cls]), _ROUND),
        "model_probability": round(float(probs[cls]), _ROUND),
        "top_features":      top,
    }
    explanation["explanation_hash"] = explanation_hash(explanation)
    return explanation


def explanation_hash(explanation: dict) -> str:
    """keccak256 of the canonical explanation (excluding the hash field itself)."""
    return keccak_hex({k: v for k, v in explanation.items() if k != "explanation_hash"})
