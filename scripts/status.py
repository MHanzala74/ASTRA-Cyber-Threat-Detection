"""Write results/status.json with explicit done / not-done lists, derived from the files that exist."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def n_lines(p):
    return sum(1 for l in p.read_text().splitlines() if l.strip()) if p.exists() else 0


def main(stage):
    hs = n_lines(R / "selection_hard_folds.jsonl")
    hp = n_lines(R / "hard_protocols.jsonl")
    items = [
        ("data cleaning + audit of the 7 files", (R / "data_cleaning_report.json").exists()),
        ("chunk-size sweep and leakage scenarios", (R / "leakage_scenarios.json").exists() and (R / "chunk_size_sweep.json").exists()),
        ("tuning, 8 trials x 5 families (tuning_summary.json)", (R / "tuning_summary.json").exists()),
        (f"hard-fold selection folds ({hs}/45)", hs >= 45),
        ("selection.json written (before any test-fold number)", (R / "selection.json").exists()),
        ("docs/compute_plan.md", (R.parent / "docs" / "compute_plan.md").exists()),
        ("final fits + test-fold metrics with CIs (final_test_metrics.json)", (R / "final_test_metrics.json").exists()),
        (f"hard protocols with CIs ({hp}/18 model x protocol runs)", hp >= 18),
        ("SSH-Patator/GoldenEye diagnostics (only if numbers differ strongly)", (R / "ssh_golden_diagnostics.jsonl").exists()),
        ("probes: out-of-scope flagging", (R / "out_of_scope_probe.json").exists()),
        ("probes: unseen-day benign FPR", (R / "unseen_benign_probe.json").exists()),
        ("probes: feature-group ablation", (R / "ablation.jsonl").exists()),
        ("probes: TreeSHAP importance", (R / "treeshap_global.json").exists()),
        ("model export to models/astra_v2 + minimal load check", (R.parent / "models" / "astra_v2" / "README.md").exists() and (R / "export_load_check.json").exists()),
        ("API tests with ARTIFACTS_DIR (deliberately NOT run: not deploying)", False),
        ("notebooks", any((R.parent / "notebooks" / "honest_eval").glob("*.ipynb"))),
        ("docs write-up (docs/REPORT.md)", (R.parent / "docs" / "REPORT.md").exists()),
    ]
    out = {"stage": stage, "written_utc": datetime.now(timezone.utc).strftime("%FT%TZ"),
           "done": [k for k, v in items if v], "not_done": [k for k, v in items if not v]}
    (R / "status.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
