"""
ASTRA - Prediction Router
Single-flow prediction, explanation and model comparison. Choose a model with `?model=<id>` (GET /models).
"""

from typing import Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app import audit
from app.audit import MODEL_VERSION
from app.config import settings
from app.explain import NotExplainable, explain_flow
from app.logger import logger
from app.models import EXPECTED_COLS, MODEL_SPECS, RESPONSE_MAP, SEVERITY_MAP, model_registry
from app.schemas import ComparisonResult, ExplainedPrediction, NetworkFlow, Prediction

router = APIRouter()

# ── Alias map (field names with slashes) ────────────────────────────────
_ALIAS_MAP = {
    "Flow_Bytes_per_s":     "Flow_Bytes/s",
    "Flow_Packets_per_s":   "Flow_Packets/s",
    "Bwd_Packets_per_s":    "Bwd_Packets/s",
    "Down_Up_Ratio":        "Down/Up_Ratio",
    "Fwd_Avg_Bytes_Bulk":   "Fwd_Avg_Bytes/Bulk",
    "Fwd_Avg_Packets_Bulk": "Fwd_Avg_Packets/Bulk",
    "Bwd_Avg_Bytes_Bulk":   "Bwd_Avg_Bytes/Bulk",
    "Bwd_Avg_Packets_Bulk": "Bwd_Avg_Packets/Bulk",
}

MODEL_QUERY = Query(None, description="Model id (see GET /models). Default: the server's default model.")


def flow_to_array(flow: NetworkFlow) -> np.ndarray:
    """Convert a NetworkFlow Pydantic model into a (1, 51) numpy array."""
    raw = flow.model_dump(by_alias=True)
    for old, new in _ALIAS_MAP.items():
        if old in raw:
            raw[new] = raw.pop(old)
    df = pd.DataFrame([raw]).reindex(columns=EXPECTED_COLS, fill_value=0.0)
    return df.values.astype(np.float64)


def resolve_model(model: Optional[str]) -> str:
    model_id = model or settings.default_model
    if model_id not in MODEL_SPECS:
        raise HTTPException(status_code=422, detail=f"Unknown model '{model_id}'. Available: {list(MODEL_SPECS)}")
    return model_id


def require_models() -> None:
    if not model_registry.is_ready():
        raise HTTPException(status_code=503, detail="Models are not loaded. Try again shortly.")


def to_prediction(model_id: str, r: dict) -> Prediction:
    verdict = r["verdict"]
    return Prediction(
        model_id=model_id,
        model_version=MODEL_VERSION,
        verdict=verdict,
        confidence=r["confidence"],
        class_probabilities=r["class_probabilities"],
        components=r["components"],
        severity=SEVERITY_MAP[verdict],
        recommended_action=RESPONSE_MAP[verdict],
        is_threat=(verdict != "benign"),
    )


LOG_TOP_K = 8   # features kept in the explanation that is stored with a logged detection


def should_log(pred: Prediction) -> bool:
    """Threats are always logged; benign verdicts only when LOG_BENIGN is on."""
    return pred.is_threat or settings.log_benign


def log_detection(pred: Prediction, x_raw_row: np.ndarray, x_scaled_row: np.ndarray,
                  explanation: Optional[dict] = None) -> None:
    """
    Write one detection to the chain + journal (sets pred.audit_record_id when it worked).
    The explanation is computed here for explainable models, so every logged record carries one;
    for models that cannot be explained the record says so and the on-chain explanation hash is zero.
    """
    status = None
    if explanation is None and MODEL_SPECS[pred.model_id].explainable:
        try:
            explanation = explain_flow(pred.model_id, x_raw_row[None, :], x_scaled_row[None, :],
                                       pred.verdict, top_k=LOG_TOP_K)
        except Exception as e:  # noqa: BLE001 - never fake an explanation, never lose the detection
            logger.error("Explanation failed for %s: %s", pred.model_id, e)
            status = "failed"
    record = audit.build_record(
        model_id=pred.model_id, verdict=pred.verdict, severity=pred.severity, is_threat=pred.is_threat,
        confidence=pred.confidence, recommended_action=pred.recommended_action,
        flow_features=dict(zip(EXPECTED_COLS, x_raw_row.tolist())), explanation=explanation,
        explanation_status=status,
    )
    ref = audit.log_detection(record, explanation)
    if ref:
        pred.audit_record_id = ref["record_id"]


def _analyze(flow: NetworkFlow, model_id: str):
    require_models()
    X = flow_to_array(flow)
    X_scaled = model_registry.scaler.transform(X)
    result = model_registry.predict(model_id, X_scaled)[0]
    return to_prediction(model_id, result), X, X_scaled


@router.post("/predict", response_model=Prediction, summary="Analyze a single network flow")
def predict_single(flow: NetworkFlow, model: Optional[str] = MODEL_QUERY):
    """
    Classify one flow with the chosen model. Every detected threat is written to the audit log
    (one on-chain transaction each, with its TreeSHAP explanation for explainable models) when the
    blockchain is connected. Benign flows are logged only if `LOG_BENIGN=true`.
    """
    model_id = resolve_model(model)
    prediction, X, X_scaled = _analyze(flow, model_id)
    if should_log(prediction):
        log_detection(prediction, X[0], X_scaled[0])
    return prediction


@router.post(
    "/predict/explain",
    response_model=ExplainedPrediction,
    summary="Analyze a flow and explain WHY (TreeSHAP feature contributions)",
)
def predict_explain(
    flow: NetworkFlow,
    model: Optional[str] = MODEL_QUERY,
    top_k: int = Query(8, ge=1, le=51, description="Top features to return"),
):
    """
    Same detection as `/predict`, plus a TreeSHAP explanation of the verdict for the models that
    support it (`xgb_shipped_cfg`, `lgbm_tuned`). For `rf_shipped_cfg` and `fusion_shipped_cfg`
    `explanation_available` is false: ASTRA has no exact explanation for them.

    The explanation hash is part of the audit record that is hashed on-chain.
    """
    model_id = resolve_model(model)
    prediction, X, X_scaled = _analyze(flow, model_id)

    explanation, note = None, None
    try:
        explanation = explain_flow(model_id, X, X_scaled, prediction.verdict, top_k=top_k)
    except NotExplainable:
        note = (f"Model '{model_id}' is not explainable in ASTRA. "
                "Use xgb_shipped_cfg or lgbm_tuned to get feature contributions.")

    if should_log(prediction):
        log_detection(prediction, X[0], X_scaled[0], explanation)

    return ExplainedPrediction(
        **prediction.model_dump(),
        explanation_available=explanation is not None,
        explanation=explanation,
        explanation_note=note,
    )


@router.post("/predict/compare", response_model=ComparisonResult, summary="Run every model on one flow")
def predict_compare(flow: NetworkFlow):
    """
    Verdict of every exposed model side by side. Comparison requests are **not** written to the
    audit log (use `/predict?model=` for that).
    """
    require_models()
    X = flow_to_array(flow)
    X_scaled = model_registry.scaler.transform(X)
    results = [to_prediction(m, model_registry.predict(m, X_scaled)[0]) for m in MODEL_SPECS]
    verdicts = {p.model_id: p.verdict for p in results}
    return ComparisonResult(verdicts=verdicts, all_agree=len(set(verdicts.values())) == 1, results=results)
