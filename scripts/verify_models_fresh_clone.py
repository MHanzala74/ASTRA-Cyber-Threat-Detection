"""Dataset-free verification of models/astra_v2 (run from a fresh clone, scikit-learn 1.5.2, warnings -> errors).

1. every file in the README table exists and matches its sha256;
2. every pickle loads and predicts; the label encoder has the class order benign..portscan;
3. both DL weight files load with astra_ml.dl_numpy and predict.
Sample rows: tests/fixtures/threat_flows.json (one per threat class)."""
import hashlib
import json
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import joblib, numpy as np, sklearn, xgboost, lightgbm  # noqa: E401  (imported before the filter is set)
from astra_ml import data, dl_numpy

M = ROOT / "models" / "astra_v2"
report = {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__, "checks": {}}
assert sklearn.__version__ == "1.5.2" and xgboost.__version__ == "2.1.1", "run under the pinned versions"

# 1. README table vs files
rows = re.findall(r"^\| ([\w.]+) \| [\d.]+ \| `([0-9a-f]{64})` \|", (M / "README.md").read_text(), re.M)
bad = []
for name, sha in rows:
    p = M / name
    ok = p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == sha
    report["checks"][f"sha256:{name}"] = ok
    if not ok:
        bad.append(name)
report["readme_files_listed"] = [r[0] for r in rows]

# 2./3. load everything with warnings as errors
warnings.simplefilter("error")
fx = json.loads((ROOT / "tests" / "fixtures" / "threat_flows.json").read_text())
labels = list(fx)
X = np.array([[fx[k][f] for f in data.FEATURES] for k in labels], dtype=np.float64)
le = joblib.load(M / "label_encoder.pkl")
report["label_encoder_classes"] = [str(c) for c in le.classes_]
report["checks"]["class_order"] = [str(c) for c in le.classes_] == data.CLASSES
sc = joblib.load(M / "scaler.pkl")
Xs = sc.transform(X)
report["fixture_rows"] = labels
report["predictions"] = {}
for f in sorted(M.glob("*.pkl")):
    if f.name in ("scaler.pkl", "label_encoder.pkl"):
        continue
    m = joblib.load(f)
    p = m.predict_proba(Xs)
    report["checks"][f"loads_and_predicts:{f.name}"] = bool(np.allclose(p.sum(1), 1, atol=1e-4)) and [int(c) for c in m.classes_] == [0, 1, 2, 3, 4]
    report["predictions"][f.name] = [data.CLASSES[i] for i in p.argmax(1)]
for f in sorted(M.glob("*_weights.npz")):
    mdl = dl_numpy.load(str(f))
    p = dl_numpy.predict_proba(mdl, X)
    report["checks"][f"dl_numpy_loads:{f.name}"] = bool(np.allclose(p.sum(1), 1, atol=1e-6))
    report["predictions"][f.name] = [data.CLASSES[i] for i in p.argmax(1)]
report["all_ok"] = all(report["checks"].values()) and not bad
print(json.dumps(report, indent=1))
sys.exit(0 if report["all_ok"] else 1)
