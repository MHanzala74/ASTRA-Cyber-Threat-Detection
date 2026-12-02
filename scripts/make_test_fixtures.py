"""
Sample a few REAL flows per class from the public ASTRA dataset (CIC-IDS-2017, release data-v1,
file mydata.csv) and write tests/fixtures/real_flows.json.

    python scripts/make_test_fixtures.py /path/to/mydata.csv

These are PLUMBING fixtures: they let the API, explanation and audit tests run on real
feature values. They are NOT an accuracy test and NOT held out from training. Selection rule:
fixed seed, random candidates per class, keep the first FLOWS_PER_CLASS flows (distinct feature
vectors) that the default model xgb_shipped_cfg classifies as that class.
"""

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from astra_ml import data  # noqa: E402

SEED = 0
FLOWS_PER_CLASS = 3
CANDIDATES_PER_CLASS = 400
ZIP_SHA256 = "3b041ba5cc88143181d7527c03a0545d810b3b7db77d17c70244a160f2da3aee"


def main(csv_path: str) -> None:
    warnings.filterwarnings("ignore")
    X, sub = data.read_raw(csv_path)
    cls = data.SUBTYPE_TO_CLASS_ID[sub]
    models = ROOT / "models" / "astra_v2"
    scaler, xgb = joblib.load(models / "scaler.pkl"), joblib.load(models / "xgb_shipped_cfg.pkl")
    rng = np.random.default_rng(SEED)

    out = {}
    for ci, name in enumerate(data.CLASSES):
        idx = rng.permutation(np.flatnonzero(cls == ci))[:CANDIDATES_PER_CLASS]
        rows = np.round(X[idx].astype(np.float64), 6)
        pred = xgb.predict(scaler.transform(rows))
        chosen, seen = [], set()
        for k in range(len(idx)):
            key = rows[k].tobytes()
            if pred[k] != ci or key in seen:
                continue
            seen.add(key)
            chosen.append({"cic_subtype": data.SUBTYPE_NAMES[int(sub[idx[k]])],
                           "features": dict(zip(data.FEATURES, rows[k].tolist()))})
            if len(chosen) == FLOWS_PER_CLASS:
                break
        out[name] = chosen

    doc = {
        "purpose": "Plumbing fixtures for API/explain/audit tests. NOT an accuracy test; the flows are not held out from training.",
        "source": "CIC-IDS-2017 as packaged in the data-v1 release (file mydata.csv); zip sha256 " + ZIP_SHA256,
        "selection": f"seed={SEED}; {CANDIDATES_PER_CLASS} random candidates per class; first {FLOWS_PER_CLASS} distinct "
                     "flows that xgb_shipped_cfg classifies as the class; values rounded to 6 decimals",
        "generator": "scripts/make_test_fixtures.py",
        "flows": out,
    }
    dst = ROOT / "tests" / "fixtures" / "real_flows.json"
    dst.write_text(json.dumps(doc, indent=1) + "\n")
    print("wrote", dst, {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main(sys.argv[1])
