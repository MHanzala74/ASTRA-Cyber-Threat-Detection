"""
ASTRA - Model registry
Loads the models from models/astra_v2 once at startup and serves them by id.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import joblib
import numpy as np

from app.config import settings
from app.logger import logger

# ── Feature columns (51, exact order from training) ────────────────────
EXPECTED_COLS = [
    "Flow_Duration", "Total_Fwd_Packets", "Total_Length_of_Fwd_Packets",
    "Fwd_Packet_Length_Max", "Fwd_Packet_Length_Min", "Fwd_Packet_Length_Mean",
    "Bwd_Packet_Length_Max", "Bwd_Packet_Length_Min", "Flow_Bytes/s", "Flow_Packets/s",
    "Flow_IAT_Mean", "Flow_IAT_Std", "Flow_IAT_Max", "Flow_IAT_Min", "Fwd_IAT_Mean",
    "Fwd_IAT_Std", "Fwd_IAT_Min", "Bwd_IAT_Total", "Bwd_IAT_Mean", "Bwd_IAT_Std",
    "Bwd_IAT_Max", "Bwd_IAT_Min", "Fwd_PSH_Flags", "Fwd_Header_Length",
    "Bwd_Header_Length", "Bwd_Packets/s", "Min_Packet_Length", "Max_Packet_Length",
    "Packet_Length_Mean", "Packet_Length_Variance", "FIN_Flag_Count", "RST_Flag_Count",
    "PSH_Flag_Count", "ACK_Flag_Count", "URG_Flag_Count", "Down/Up_Ratio",
    "Fwd_Avg_Bytes/Bulk", "Fwd_Avg_Packets/Bulk", "Fwd_Avg_Bulk_Rate",
    "Bwd_Avg_Bytes/Bulk", "Bwd_Avg_Packets/Bulk", "Bwd_Avg_Bulk_Rate",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward", "act_data_pkt_fwd",
    "min_seg_size_forward", "Active_Mean", "Active_Std", "Active_Max",
    "Active_Min", "Idle_Std",
]

# ── Class labels (order of the label encoder / the models' `classes_`) ─
CLASSES = ["benign", "bruteforce", "ddos", "dos", "portscan"]

# ── Severity mapping ────────────────────────────────────────────────────
SEVERITY_MAP = {
    "benign":     "none",
    "bruteforce": "high",
    "ddos":       "critical",
    "dos":        "critical",
    "portscan":   "medium",
}

# ── Recommended actions ─────────────────────────────────────────────────
RESPONSE_MAP = {
    "benign":     "No action required.",
    "bruteforce": "Block source IP. Enable account lockout policy.",
    "ddos":       "Activate DDoS mitigation. Rate-limit source. Alert NOC.",
    "dos":        "Rate-limit traffic. Block offending IP. Alert security team.",
    "portscan":   "Flag source IP for monitoring. Review firewall rules.",
}


def make_verdict(rf_label: str, xgb_label: str) -> str:
    """
    RF + XGBoost fusion rule:
    - Agreement  -> the agreed label
    - One benign -> the threat (safer choice)
    - Both threats differ -> prefer RF
    """
    if rf_label == xgb_label:
        return rf_label
    if rf_label == "benign":
        return xgb_label
    if xgb_label == "benign":
        return rf_label
    return rf_label


# ── Model catalogue ─────────────────────────────────────────────────────
@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    family: str                      # xgb | lgbm | rf | fusion
    pickle: Optional[str]            # file in models/astra_v2 (None for the fusion)
    explainable: bool
    explanation_method: Optional[str]
    result_key: str                  # key of this model in results/final_test_metrics.json
    config_key: str                  # key in models/astra_v2/metadata.json["configs"]
    description: str


MODEL_SPECS: dict[str, ModelSpec] = {s.id: s for s in [
    ModelSpec("xgb_shipped_cfg", "XGBoost (shipped hyper-parameters)", "xgb", "xgb_shipped_cfg.pkl",
              True, "TreeSHAP (XGBoost pred_contribs)", "xgb_shipped_cfg", "xgb_shipped_cfg",
              "Default model. Gradient-boosted trees; the model whose explanations ASTRA was built around."),
    ModelSpec("lgbm_tuned", "LightGBM (tuned)", "lgbm", "lgbm_tuned.pkl",
              True, "TreeSHAP (LightGBM pred_contrib)", "lgbm", "lgbm",
              "Gradient-boosted trees, hyper-parameters chosen by the tuning study."),
    ModelSpec("rf_shipped_cfg", "Random Forest (shipped hyper-parameters)", "rf", "rf_shipped_cfg.pkl",
              False, None, "rf_shipped_cfg", "rf_shipped_cfg",
              "Random Forest with the shipped hyper-parameters (see the bootstrap note on the card)."),
    ModelSpec("fusion_shipped_cfg", "RF + XGBoost fusion (shipped hyper-parameters)", "fusion", None,
              False, None, "fusion_shipped_cfg", "rf_shipped_cfg",
              "Runs rf_shipped_cfg and xgb_shipped_cfg and combines their labels with the fusion rule."),
]}
FUSION_COMPONENTS = ("rf_shipped_cfg", "xgb_shipped_cfg")


class ModelRegistry:
    """Loads every exposed model once and predicts by model id."""

    def __init__(self):
        self._loaded = False
        self.scaler = None
        self.le = None
        self._est: dict[str, object] = {}

    def load(self) -> None:
        if self._loaded:
            return
        d = settings.models_dir
        files = ["scaler.pkl", "label_encoder.pkl"] + [s.pickle for s in MODEL_SPECS.values() if s.pickle]
        missing = [f for f in files if not (d / f).exists()]
        if missing:
            raise FileNotFoundError(f"Missing model files in {d}: {missing}")

        logger.info("Loading ML models from %s ...", d)
        self.scaler = joblib.load(d / "scaler.pkl")
        self.le = joblib.load(d / "label_encoder.pkl")
        if [str(c) for c in self.le.classes_] != CLASSES:
            raise RuntimeError(f"Unexpected class order {list(self.le.classes_)}; expected {CLASSES}")
        for spec in MODEL_SPECS.values():
            if spec.pickle:
                self._est[spec.id] = joblib.load(d / spec.pickle)
        self._loaded = True
        logger.info("ML models loaded: %s", ", ".join(MODEL_SPECS))

    def is_ready(self) -> bool:
        return self._loaded

    @staticmethod
    def spec(model_id: str) -> ModelSpec:
        try:
            return MODEL_SPECS[model_id]
        except KeyError:
            raise KeyError(model_id) from None

    def estimator(self, model_id: str):
        return self._est[model_id]

    def _proba(self, model_id: str, X_scaled: np.ndarray) -> np.ndarray:
        return self._est[model_id].predict_proba(X_scaled)

    def predict(self, model_id: str, X_scaled: np.ndarray) -> list[dict]:
        """
        One dict per row: verdict, confidence (None for the fusion), class_probabilities
        (None for the fusion) and components (only for the fusion).
        """
        spec = self.spec(model_id)
        if spec.family == "fusion":
            rf_id, xgb_id = FUSION_COMPONENTS
            rf_p, xgb_p = self._proba(rf_id, X_scaled), self._proba(xgb_id, X_scaled)
            out = []
            for a, b in zip(rf_p, xgb_p):
                rf_l, xgb_l = CLASSES[int(a.argmax())], CLASSES[int(b.argmax())]
                out.append({
                    "verdict": make_verdict(rf_l, xgb_l),
                    "confidence": None,
                    "class_probabilities": None,
                    "components": {
                        "rf_shipped_cfg":  {"label": rf_l,  "confidence": round(float(a.max()), 4)},
                        "xgb_shipped_cfg": {"label": xgb_l, "confidence": round(float(b.max()), 4)},
                    },
                })
            return out

        proba = self._proba(model_id, X_scaled)
        return [{
            "verdict": CLASSES[int(p.argmax())],
            "confidence": round(float(p.max()), 4),
            "class_probabilities": {c: round(float(v), 4) for c, v in zip(CLASSES, p)},
            "components": None,
        } for p in proba]


# ── Global registry ───────────────────────────────────────────────────
model_registry = ModelRegistry()
