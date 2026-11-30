"""Unit tests for the honest-evaluation helpers (src/astra_ml)."""
import ast
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from astra_ml import data, metrics, splits  # noqa: E402


def test_feature_list_matches_deployed_api():
    src = (ROOT / "app" / "models.py").read_text()
    block = re.search(r"EXPECTED_COLS = \[(.*?)\]", src, re.S).group(1)
    assert re.findall(r'"([^"]+)"', block) == data.FEATURES


def test_class_order_matches_shipped_label_encoder():
    joblib = pytest.importorskip("joblib")
    le = joblib.load(ROOT / "artifacts" / "label_encoder.pkl")
    assert list(le.classes_) == data.CLASSES


def test_fusion_rule_equals_app_make_verdict():
    src = (ROOT / "app" / "routers" / "predict.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "make_verdict")
    ns = {}
    exec(compile(ast.Module([fn], []), "predict.py", "exec"), ns)
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 5, 3000), rng.integers(0, 5, 3000)
    ref = np.array([data.CLASSES.index(ns["make_verdict"](data.CLASSES[i], data.CLASSES[j])) for i, j in zip(a, b)])
    assert (metrics.fuse_rf_xgb(a, b) == ref).all()


def test_metrics_match_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 4000)
    p = np.where(rng.random(4000) < 0.8, y, rng.integers(0, 5, 4000))
    m = metrics.metrics_from_cm(metrics.confusion(y, p))
    assert m["macro_f1"] == pytest.approx(sk.f1_score(y, p, average="macro"))
    assert m["mcc"] == pytest.approx(sk.matthews_corrcoef(y, p))
    g = rng.integers(0, 40, 4000)
    cg, _ = metrics.cm_by_group(y, p, g)
    assert (cg.sum(0) == metrics.confusion(y, p)).all()


def test_grouped_split_never_shares_a_chunk():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 5, 20000)
    groups = splits.assign_chunks(len(y), 100)
    sp = splits.outer_inner(y, groups, seed=3)
    for a, b in [("test", "dev"), ("val", "tr")]:
        assert not set(groups[sp[a]]) & set(groups[sp[b]])
    assert not set(sp["test"]) & set(sp["dev"]) and not set(sp["val"]) & set(sp["tr"])
    assert set(sp["tr"]) | set(sp["val"]) == set(sp["dev"])


def test_label_mapping_handles_mojibake_web_attack_labels():
    assert data.label_to_subtype("Web Attack \ufffd Brute Force") == 10
    assert data.label_to_subtype("Web Attack ï¿½ XSS") == 11
    assert data.label_to_subtype("Web Attack � Sql Injection") == 12
    assert data.label_to_subtype("BENIGN") == 0
