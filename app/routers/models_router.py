"""
ASTRA - Models Router
Model cards (metrics read from results/) for every model the API serves.
"""

from fastapi import APIRouter, HTTPException

from app import model_cards
from app.config import settings
from app.models import MODEL_SPECS

router = APIRouter()


@router.get("/models", summary="List the available models with their cards")
def list_models():
    """
    Every model that can be selected with `?model=`. All numbers come from files in `results/`
    (single seed, CIC-IDS-2017). `study_wide_limits` shows what happened to other models
    when an attack variant was missing from training.
    """
    return {
        "default": settings.default_model,
        "models": [model_cards.card(m) for m in MODEL_SPECS],
        "study_wide_limits": model_cards.study_wide_limits(),
    }


@router.get("/models/{model_id}", summary="Card of one model")
def get_model(model_id: str):
    if model_id not in MODEL_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown model '{model_id}'. Available: {list(MODEL_SPECS)}")
    return model_cards.card(model_id)
