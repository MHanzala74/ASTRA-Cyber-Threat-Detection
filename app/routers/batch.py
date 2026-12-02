"""
ASTRA - Batch Prediction Router
Supports JSON body (up to 1000 flows) and CSV upload (up to 5000 rows).
"""

import io
import numpy as np
import pandas as pd
from collections import Counter
from fastapi import APIRouter, HTTPException, UploadFile, File

from typing import Optional

from app.schemas import Prediction, BatchRequest, BatchPrediction
from app.models import model_registry, EXPECTED_COLS
from app.routers.predict import MODEL_QUERY, flow_to_array, log_detection, require_models, resolve_model, should_log, to_prediction
from app.logger import logger

router = APIRouter()

MAX_JSON_FLOWS = 1_000
MAX_CSV_ROWS   = 5_000


def _build_predictions(model_id: str, X_scaled: np.ndarray) -> list[Prediction]:
    return [to_prediction(model_id, r) for r in model_registry.predict(model_id, X_scaled)]


def _log_threats(preds: list[Prediction], X_raw: np.ndarray, X_scaled: np.ndarray):
    """Log detected threats (and benign flows if LOG_BENIGN): one on-chain transaction + journal entry each."""
    logged = 0
    for p, row, row_scaled in zip(preds, X_raw, X_scaled):
        if should_log(p):
            log_detection(p, row, row_scaled)
            logged += p.audit_record_id is not None
    if logged:
        logger.info("Audit log: %d record(s) written from batch", logged)


def _make_batch_response(model_id: str, preds: list[Prediction]) -> BatchPrediction:
    return BatchPrediction(
        model_id=model_id,
        total_flows=len(preds),
        threats_found=sum(1 for p in preds if p.is_threat),
        results=preds,
        summary=dict(Counter(p.verdict for p in preds)),
    )


# ── JSON batch ─────────────────────────────────────────────────────────
@router.post(
    "/predict/batch",
    response_model=BatchPrediction,
    summary=f"Analyze multiple flows (JSON, max {MAX_JSON_FLOWS})",
)
def predict_batch(request: BatchRequest, model: Optional[str] = MODEL_QUERY):
    """Analyze up to **1,000** network flows in a single JSON request with the chosen model."""
    model_id = resolve_model(model)
    require_models()

    if len(request.flows) > MAX_JSON_FLOWS:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {MAX_JSON_FLOWS} flows per request. Received {len(request.flows)}.",
        )

    X        = np.vstack([flow_to_array(f) for f in request.flows])
    X_scaled = model_registry.scaler.transform(X)
    preds    = _build_predictions(model_id, X_scaled)

    _log_threats(preds, X, X_scaled)
    return _make_batch_response(model_id, preds)


# ── CSV upload ─────────────────────────────────────────────────────────
@router.post(
    "/predict/csv",
    response_model=BatchPrediction,
    summary=f"Analyze flows from CSV upload (max {MAX_CSV_ROWS} rows)",
)
async def predict_csv(file: UploadFile = File(...), model: Optional[str] = MODEL_QUERY):
    """
    Upload a **.csv** file containing network flow features.
    Columns must match the expected 51-feature schema (missing columns default to 0).
    Maximum **5,000 rows** per upload.
    """
    model_id = resolve_model(model)
    require_models()

    if not (file.filename or "").endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    contents = await file.read()

    try:
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"CSV parse error: {e}")

    if len(df) > MAX_CSV_ROWS:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {MAX_CSV_ROWS} rows per file. Received {len(df)}.",
        )

    df.columns = df.columns.str.strip()
    df = df.reindex(columns=EXPECTED_COLS, fill_value=0.0).fillna(0.0)

    try:
        X_raw = df.values.astype(np.float64)
        X_scaled = model_registry.scaler.transform(X_raw)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Feature scaling error: {e}")

    preds = _build_predictions(model_id, X_scaled)

    _log_threats(preds, X_raw, X_scaled)
    logger.info("CSV prediction: %d flows, %d threats", len(preds), sum(1 for p in preds if p.is_threat))
    return _make_batch_response(model_id, preds)
