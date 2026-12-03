"""
Explanation tests. The flows are real CIC-IDS-2017 rows used as plumbing fixtures (see
tests/fixtures/real_flows.json); these tests check that explanations are faithful to the
model, not how accurate the model is.
"""
import json

import numpy as np
import pytest

from app.explain import NotExplainable, explain_flow, explanation_hash
from app.models import CLASSES, EXPECTED_COLS

EXPLAINABLE = ["xgb_shipped_cfg", "lgbm_tuned"]


def _xy(registry, flows, cls, i=0):
    X = np.array([[flows[cls][i][c] for c in EXPECTED_COLS]])
    return X, registry.scaler.transform(X)


@pytest.mark.parametrize("model_id", EXPLAINABLE)
@pytest.mark.parametrize("cls", CLASSES)
def test_explanation_is_faithful_to_the_model(registry, real_flows, model_id, cls):
    """base + sum(all contributions) = class margin, and softmax of the margins = predict_proba."""
    X, Xs = _xy(registry, real_flows, cls)
    label = registry.predict(model_id, Xs)[0]["verdict"]
    exp = explain_flow(model_id, X, Xs, label, top_k=51)

    proba = registry.estimator(model_id).predict_proba(Xs)[0][CLASSES.index(label)]
    assert exp["model_probability"] == pytest.approx(proba, abs=1e-3)

    total = exp["base_value"] + sum(f["contribution"] for f in exp["top_features"])
    assert total == pytest.approx(exp["class_margin"], abs=5e-3)
    assert exp["model_id"] == model_id and exp["target_class"] == label


@pytest.mark.parametrize("model_id", EXPLAINABLE)
def test_top_features_sorted_and_directional(registry, real_flows, model_id):
    X, Xs = _xy(registry, real_flows, "dos")
    exp = explain_flow(model_id, X, Xs, "dos", top_k=5)
    mags = [abs(f["contribution"]) for f in exp["top_features"]]
    assert mags == sorted(mags, reverse=True) and len(mags) == 5
    for f in exp["top_features"]:
        assert f["direction"] == ("supports" if f["contribution"] > 0 else "opposes")
        assert f["feature"] in EXPECTED_COLS


def test_methods_are_named_per_model(registry, real_flows):
    X, Xs = _xy(registry, real_flows, "dos")
    assert "XGBoost" in explain_flow("xgb_shipped_cfg", X, Xs, "dos")["method"]
    assert "LightGBM" in explain_flow("lgbm_tuned", X, Xs, "dos")["method"]


def test_hash_changes_when_explanation_changes(registry, real_flows):
    X, Xs = _xy(registry, real_flows, "dos")
    exp = explain_flow("xgb_shipped_cfg", X, Xs, "dos")
    assert exp["explanation_hash"] == explanation_hash(exp)
    tampered = json.loads(json.dumps(exp))
    tampered["top_features"][0]["contribution"] += 0.5
    assert explanation_hash(tampered) != exp["explanation_hash"]


@pytest.mark.parametrize("model_id", ["rf_shipped_cfg", "fusion_shipped_cfg"])
def test_models_without_explanation_method_say_so(registry, real_flows, model_id):
    X, Xs = _xy(registry, real_flows, "dos")
    with pytest.raises(NotExplainable):
        explain_flow(model_id, X, Xs, "dos")
