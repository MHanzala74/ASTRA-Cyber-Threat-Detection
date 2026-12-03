"""
ASTRA — Model cards

Every number on a card is read from a file in results/ (and models/astra_v2/metadata.json);
nothing is typed in here. If a file or an entry is missing the field is null and the card says so.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

from app.config import settings
from app.models import CLASSES, MODEL_SPECS, ModelSpec

BOOTSTRAP_NOTE = (
    "Each tree is grown on a bootstrap sample of at most {n:,} rows (max_samples); "
    "the model shipped before astra_v2 had no such limit."
)

GENERAL_LIMITS = [
    "Results are from a single training seed on CIC-IDS-2017; confidence intervals come from resampling "
    "the held-out test chunks and do not cover seed-to-seed variation.",
    "PortScan has very few distinct flows (see results/data_cleaning_report.json and the per-class counts in test_rows_per_class), so its per-class numbers are uncertain.",
    "On benign traffic from a capture period that was not in training, all models raised false alarms "
    "(see unseen_period_benign_fpr) at thresholds matched to the stated in-period false-alarm rate.",
    "Bot traffic (not a training class) was essentially never flagged as a threat by any exposed model.",
    "Attack variants missing from training can lower detection sharply (see study_wide_limits). "
    "Those leave-one-variant-out runs were not done for the four exposed models.",
]


def _read(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=1)
def _results() -> dict:
    r = settings.results_dir
    return {
        "final": _read(r / "final_test_metrics.json"),
        "unseen": _read(r / "matched_fpr_unseen.json"),
        "oos": _read(r / "out_of_scope_probe.json"),
        "meta": _read(settings.models_dir / "metadata.json"),
        "hard": _read_jsonl(r / "hard_protocols.jsonl"),
    }


def _read_jsonl(path: Path) -> list:
    try:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, ValueError):
        return []


def clear_cache() -> None:
    _results.cache_clear()


def _test_fold(spec: ModelSpec) -> Optional[dict]:
    final = _results()["final"]
    entry = (final or {}).get("models", {}).get(spec.result_key)
    if not entry:
        return None
    m, ci = entry["metrics"], entry["ci95"]
    keys = ["accuracy", "macro_f1", "mcc", "balanced_accuracy", "benign_fpr", "attack_detection_rate"]
    return {
        "n_test_rows": final["n_test"],
        "test_rows_per_class": final["test_rows_per_class"],
        "metrics": {k: m[k] for k in keys},
        "ci95": {k: ci[k] for k in ("macro_f1", "benign_fpr", "attack_detection_rate")},
        "per_class_f1": {c: m[f"f1_{i}"] for i, c in enumerate(CLASSES)},
        "source": "results/final_test_metrics.json",
    }


def _unseen_period(spec: ModelSpec) -> Optional[dict]:
    entry = ((_results()["unseen"] or {}).get("models") or {}).get(spec.result_key)
    if not entry:
        return None
    return {
        "by_benign_fpr_target_in_period": {
            target: {"unseen_period_fpr": v["unseen_day_fpr"], "ci95": v["ci95"]}
            for target, v in entry.items()
        },
        "source": "results/matched_fpr_unseen.json",
    }


def _out_of_scope(spec: ModelSpec) -> Optional[dict]:
    entry = ((_results()["oos"] or {}).get("models") or {}).get(spec.result_key)
    if not entry:
        return None
    return {
        "share_flagged_as_threat": {
            name: {"n": v["n"], **{k: v["flagged"][k] for k in ("point", "lo", "hi")}}
            for name, v in entry.items()
        },
        "source": "results/out_of_scope_probe.json",
    }


def study_wide_limits() -> dict:
    """Leave-one-variant-out macro-F1 of the models that WERE run (tuned XGBoost #4, MLP, CNN)."""
    by_model: dict[str, dict] = {}
    for row in _results()["hard"]:
        by_model.setdefault(row["model"], {})[row["protocol"]] = round(row["metrics"]["macro_f1"], 4)
    return {
        "model_labels": {
            "best_xgb": "tuned XGBoost #4 (xgb_tuned_4, not served by the API)",
            "best_overall:dl": "MLP / DL #7 (not served by the API)",
            "cnn_untuned": "1D-CNN (not served by the API)",
        },
        "macro_f1_by_protocol": by_model,
        "note": "Protocols named loso:<variant> train without that attack variant. These runs cover only the "
                "models listed here, not the exposed models; they show that unseen variants can lower performance.",
        "source": "results/hard_protocols.jsonl",
    }


@lru_cache(maxsize=None)
def card(model_id: str) -> dict:
    spec = MODEL_SPECS[model_id]
    meta = _results()["meta"] or {}
    cfg = (meta.get("configs") or {}).get(spec.config_key)
    notes = []
    if cfg and cfg.get("max_samples"):
        notes.append(BOOTSTRAP_NOTE.format(n=cfg["max_samples"]))
    if not spec.explainable:
        notes.append("Not explainable in ASTRA: use xgb_shipped_cfg or lgbm_tuned to get feature contributions.")
    if spec.family == "fusion":
        notes.append("No single probability: the response lists the label and confidence of each component.")
    test_fold, unseen, oos = _test_fold(spec), _unseen_period(spec), _out_of_scope(spec)
    for value, what in ((test_fold, "test-fold metrics"), (unseen, "unseen-period false-alarm rates"),
                        (oos, "the out-of-scope probe")):
        if value is None:
            notes.append(f"results/ has no entry for this model for {what}; nothing is shown rather than an estimate.")
    return {
        "id": spec.id,
        "name": spec.name,
        "family": spec.family,
        "description": spec.description,
        "default": spec.id == settings.default_model,
        "explainable": spec.explainable,
        "explanation_method": spec.explanation_method,
        "model_version": "astra_v2",
        "hyperparameters": cfg,
        "training": {
            "rows": meta.get("final_training_rows"),
            "rows_per_class": meta.get("final_training_rows_per_class"),
            "source": "models/astra_v2/metadata.json",
        },
        "test_fold": test_fold,
        "unseen_period_benign_fpr": unseen,
        "out_of_scope_probe": oos,
        "notes": notes,
        "limitations": GENERAL_LIMITS,
    }
