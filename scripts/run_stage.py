"""Run one (resumable) stage of the honest-evaluation study:  python scripts/run_stage.py <stage> [...]

stages: tune | hardsel | select | final | report | hard | all
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from astra_ml import pipeline as P  # noqa: E402


def main(stages):
    c = P.context()
    P.split_summary(c)
    for st in stages:
        print(f"=== stage {st}", flush=True)
        if st == "tune":
            P.stage_tune(c, log=lambda s: print(s, flush=True))
            P.stage_tune_dl(c)
        elif st == "hardsel":
            P.stage_hard_selection(c, log=lambda s: print(s, flush=True))
        elif st == "select":
            P.summarize_tuning()
            sel = P.select_final()
            print(json.dumps({k: v for k, v in sel.items() if k not in ("candidates", "chosen_per_family", "configs")}, indent=1))
        elif st == "final":
            names = [n for n in os.environ.get("ASTRA_FINAL_NAMES", "").split(",") if n] or None
            P.stage_final(c, json.loads((P.RES / "selection.json").read_text()), names=names, log=lambda s: print(s, flush=True))
        elif st == "report":
            P.report_final(c, json.loads((P.RES / "selection.json").read_text()))
        elif st == "hard":
            sel = json.loads((P.RES / "selection.json").read_text())
            tags = [("best_overall:" + sel["best_overall"], sel["best_overall"]), ("best_xgb", "xgb")]
            for tag, fam in dict(tags).items() if False else tags:
                P.run_hard(c, tag, fam, sel["configs"][fam], log=lambda s: print(s, flush=True))
        elif st == "probes":
            import traceback
            sel = json.loads((P.RES / "selection.json").read_text())
            cleaned = os.environ.get("ASTRA_CLEANED_CSV", "/home/claude/data/cicids2017_cleaned.csv")
            for name, fn in [("oos", lambda: P.oos_report(c, sel)), ("treeshap", lambda: P.shap_global(c)),
                             ("ablation", lambda: P.ablation(c, sel, log=lambda s: print(s, flush=True))),
                             ("unseen_benign", lambda: P.unseen_benign_probe(c, sel, cleaned, log=lambda s: print(s, flush=True)))]:
                try:
                    fn(); print(f"probe {name}: ok", flush=True)
                except Exception:
                    print(f"probe {name}: FAILED", flush=True); traceback.print_exc()
        elif st == "extras":
            P.score_extra_candidate(c, "dl_cnn_untuned", "dl", P.CNN_CFG, log=lambda s: print(s, flush=True))
        elif st == "hardscores":
            sel = json.loads((P.RES / "selection.json").read_text())
            for tag, fam, cfg in [("best_xgb", "xgb", sel["configs"]["xgb"]), ("best_overall:" + sel["best_overall"], sel["best_overall"], sel["configs"][sel["best_overall"]]),
                                  ("cnn_untuned", "dl", P.CNN_CFG)]:
                P.run_hard(c, tag, fam, cfg, log=lambda s: print(s, flush=True))
        elif st == "fpr":
            P.fpr_analysis_hard(); P.fpr_analysis_oos_unseen(c, json.loads((P.RES / "selection.json").read_text()))
        elif st == "export":
            meta = P.export_models_v2(c, json.loads((P.RES / "selection.json").read_text()), log=lambda s: print(s, flush=True))
            print({k: v["mb"] for k, v in meta["files"].items()})
        elif st == "unseen":
            P.unseen_benign_probe(c, json.loads((P.RES / "selection.json").read_text()), os.environ.get("ASTRA_CLEANED_CSV", "/home/claude/data/cicids2017_cleaned.csv"), log=lambda s: print(s, flush=True))
        elif st == "loadcheck":
            print(json.dumps(P.load_check(), indent=1))
        elif st == "diag":
            P.ssh_golden_diagnostics(c, json.loads((P.RES / "selection.json").read_text()), log=lambda s: print(s, flush=True))
        elif st == "all":
            main(["tune", "hardsel", "select", "final", "report", "hard"])


if __name__ == "__main__":
    main(sys.argv[1:] or ["all"])
