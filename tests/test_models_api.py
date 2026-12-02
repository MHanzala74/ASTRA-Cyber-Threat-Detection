"""
Multi-model API tests.

The flows in tests/fixtures/real_flows.json are real CIC-IDS-2017 rows chosen so that the
default model classifies them as their class. They are PLUMBING fixtures: they check that the
API wiring works, not how accurate any model is (accuracy is in results/).
"""
import io
import json

import numpy as np
import pytest

from app import model_cards
from app.models import CLASSES, EXPECTED_COLS, MODEL_SPECS, make_verdict
from tests.conftest import ROOT

URL = "/api/v1"
MODEL_IDS = ["xgb_shipped_cfg", "lgbm_tuned", "rf_shipped_cfg", "fusion_shipped_cfg"]


def test_exactly_the_requested_models_are_exposed():
    assert list(MODEL_SPECS) == MODEL_IDS


def test_classes_are_the_five_label_encoder_classes(registry):
    assert CLASSES == [str(c) for c in registry.le.classes_]
    assert "infiltration" not in CLASSES


def test_registry_matches_underlying_estimators(registry, real_flows):
    rows = np.array([[f[c] for c in EXPECTED_COLS] for fl in real_flows.values() for f in fl])
    Xs = registry.scaler.transform(rows)
    for mid in ["xgb_shipped_cfg", "lgbm_tuned", "rf_shipped_cfg"]:
        expected = [CLASSES[i] for i in registry.estimator(mid).predict(Xs).astype(int)] \
            if mid != "rf_shipped_cfg" else [str(registry.le.classes_[i]) for i in registry.estimator(mid).predict(Xs)]
        got = [r["verdict"] for r in registry.predict(mid, Xs)]
        assert got == expected
    fused = [r["verdict"] for r in registry.predict("fusion_shipped_cfg", Xs)]
    rf = [r["verdict"] for r in registry.predict("rf_shipped_cfg", Xs)]
    xg = [r["verdict"] for r in registry.predict("xgb_shipped_cfg", Xs)]
    assert fused == [make_verdict(a, b) for a, b in zip(rf, xg)]


# ── /models ──────────────────────────────────────────────────────────
def test_models_endpoint_lists_cards(client):
    body = client.get(f"{URL}/models").json()
    assert body["default"] == "xgb_shipped_cfg"
    assert [m["id"] for m in body["models"]] == MODEL_IDS
    defaults = [m["id"] for m in body["models"] if m["default"]]
    assert defaults == ["xgb_shipped_cfg"]


def test_unexposed_models_have_no_card(client):
    for mid in ["dl7", "cnn", "rf_tuned_7", "xgb_tuned_4"]:
        assert client.get(f"{URL}/models/{mid}").status_code == 404


def test_card_numbers_are_read_from_results_files(client):
    final = json.loads((ROOT / "results" / "final_test_metrics.json").read_text())["models"]
    key = {"xgb_shipped_cfg": "xgb_shipped_cfg", "lgbm_tuned": "lgbm",
           "rf_shipped_cfg": "rf_shipped_cfg", "fusion_shipped_cfg": "fusion_shipped_cfg"}
    for mid in MODEL_IDS:
        card = client.get(f"{URL}/models/{mid}").json()
        assert card["test_fold"]["metrics"]["macro_f1"] == final[key[mid]]["metrics"]["macro_f1"]
        assert card["test_fold"]["metrics"]["benign_fpr"] == final[key[mid]]["metrics"]["benign_fpr"]
        assert card["test_fold"]["ci95"]["macro_f1"] == final[key[mid]]["ci95"]["macro_f1"]


def test_unseen_period_fpr_comes_from_results_and_fusion_has_none(client):
    unseen = json.loads((ROOT / "results" / "matched_fpr_unseen.json").read_text())["models"]
    card = client.get(f"{URL}/models/xgb_shipped_cfg").json()
    got = card["unseen_period_benign_fpr"]["by_benign_fpr_target_in_period"]["0.005"]["unseen_period_fpr"]
    assert got == unseen["xgb_shipped_cfg"]["0.005"]["unseen_day_fpr"]
    fusion = client.get(f"{URL}/models/fusion_shipped_cfg").json()
    assert fusion["unseen_period_benign_fpr"] is None
    assert any("unseen-period" in n for n in fusion["notes"])


def test_rf_card_states_the_bootstrap_limit(client):
    for mid in ["rf_shipped_cfg", "fusion_shipped_cfg"]:
        notes = " ".join(client.get(f"{URL}/models/{mid}").json()["notes"])
        assert "at most 187,000 rows" in notes and "no such limit" in notes


def test_cards_state_limits_and_no_robustness_claim(client):
    card = client.get(f"{URL}/models/xgb_shipped_cfg").json()
    text = " ".join(card["limitations"]).lower()
    assert "single training seed" in text and "bot" in text and "unseen" in text
    assert "robust" not in json.dumps(card).lower().replace("not robust", "")


def test_study_wide_limits_come_from_hard_protocols(client):
    lim = client.get(f"{URL}/models").json()["study_wide_limits"]
    assert "best_xgb" in lim["macro_f1_by_protocol"]
    assert lim["source"] == "results/hard_protocols.jsonl"


def test_missing_results_gives_null_not_invented_numbers(monkeypatch, tmp_path):
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path))
    model_cards.clear_cache(); model_cards.card.cache_clear()
    try:
        card = model_cards.card("xgb_shipped_cfg")
        assert card["test_fold"] is None and card["unseen_period_benign_fpr"] is None
    finally:
        monkeypatch.undo()
        model_cards.clear_cache(); model_cards.card.cache_clear()


# ── /predict ─────────────────────────────────────────────────────────
@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_predict_every_model(client, real_flows, model_id):
    """Plumbing: each model answers with a valid schema for a flow of every class."""
    for cls, flows in real_flows.items():
        r = client.post(f"{URL}/predict?model={model_id}", json=flows[0])
        assert r.status_code == 200, r.text
        p = r.json()
        assert p["model_id"] == model_id and p["model_version"] == "astra_v2"
        assert p["verdict"] in CLASSES and p["is_threat"] == (p["verdict"] != "benign")
        if model_id == "fusion_shipped_cfg":
            assert p["confidence"] is None and set(p["components"]) == {"rf_shipped_cfg", "xgb_shipped_cfg"}
        else:
            assert 0 <= p["confidence"] <= 1 and set(p["class_probabilities"]) == set(CLASSES)


def test_default_model_is_xgboost_and_classifies_the_fixtures(client, real_flows):
    for cls, flows in real_flows.items():
        for flow in flows:
            p = client.post(f"{URL}/predict", json=flow).json()
            assert p["model_id"] == "xgb_shipped_cfg" and p["verdict"] == cls   # fixtures were chosen this way


def test_unknown_model_is_rejected(client, real_flows):
    r = client.post(f"{URL}/predict?model=mlp", json=real_flows["dos"][0])
    assert r.status_code == 422 and "xgb_shipped_cfg" in r.json()["detail"]


def test_compare_returns_every_model_and_does_not_log(client, chain, real_flows):
    r = client.post(f"{URL}/predict/compare", json=real_flows["dos"][0])
    assert r.status_code == 200
    body = r.json()
    assert set(body["verdicts"]) == set(MODEL_IDS) and len(body["results"]) == 4
    assert body["all_agree"] == (len(set(body["verdicts"].values())) == 1)
    assert chain.contract.functions.totalRecords().call() == 0


def test_explain_for_explainable_and_not_explainable_models(client, real_flows):
    flow = real_flows["dos"][0]
    for mid in ["xgb_shipped_cfg", "lgbm_tuned"]:
        b = client.post(f"{URL}/predict/explain?model={mid}", json=flow).json()
        assert b["explanation_available"] and b["explanation"]["model_id"] == mid
        assert len(b["explanation"]["top_features"]) == 8
    for mid in ["rf_shipped_cfg", "fusion_shipped_cfg"]:
        b = client.post(f"{URL}/predict/explain?model={mid}", json=flow).json()
        assert b["explanation_available"] is False and b["explanation"] is None
        assert "not explainable" in b["explanation_note"]


# ── batch / csv ──────────────────────────────────────────────────────
def test_batch_uses_the_chosen_model(client, real_flows):
    flows = [real_flows[c][0] for c in CLASSES]
    for mid in MODEL_IDS:
        b = client.post(f"{URL}/predict/batch?model={mid}", json={"flows": flows}).json()
        assert b["model_id"] == mid and b["total_flows"] == 5
        assert b["threats_found"] == sum(r["is_threat"] for r in b["results"])


def test_csv_upload_with_model(client, real_flows):
    import pandas as pd
    df = pd.DataFrame([real_flows[c][0] for c in CLASSES])[EXPECTED_COLS]
    buf = io.BytesIO(df.to_csv(index=False).encode())
    r = client.post(f"{URL}/predict/csv?model=lgbm_tuned", files={"file": ("flows.csv", buf, "text/csv")})
    assert r.status_code == 200 and r.json()["model_id"] == "lgbm_tuned" and r.json()["total_flows"] == 5
