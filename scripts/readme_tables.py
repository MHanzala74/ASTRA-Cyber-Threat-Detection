"""
Generate the README tables from the result files, so no number in the README is typed by hand.

    python scripts/readme_tables.py            # print the blocks
    python scripts/readme_tables.py --write    # replace the blocks between the markers in README.md

Markers in the README:  <!-- BEGIN:name -->  ...  <!-- END:name -->
tests/test_readme_tables.py fails when the README blocks differ from this output.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.models import MODEL_SPECS  # noqa: E402

R = ROOT / "results"


def load(name):
    return json.loads((R / name).read_text())


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def ci(c, f):
    return f"[{f(c[0])}, {f(c[1])}]"


def models_test_fold() -> str:
    final = load("final_test_metrics.json")
    rows = ["| Model | Macro-F1 [95% CI] | Benign false-alarm rate [95% CI] | Attack detection rate | Explanation |",
            "|---|---|---|---|---|"]
    for spec in MODEL_SPECS.values():
        e = final["models"][spec.result_key]
        m, c = e["metrics"], e["ci95"]
        expl = spec.explanation_method or "none"
        rows.append(f"| `{spec.id}` | {m['macro_f1']:.4f} {ci(c['macro_f1'], lambda v: f'{v:.4f}')} | "
                    f"{pct(m['benign_fpr'])} {ci(c['benign_fpr'], lambda v: pct(v))} | "
                    f"{pct(m['attack_detection_rate'])} | {expl} |")
    rows.append("")
    rows.append(f"Test fold: {final['n_test']:,} flows; single seed; source `results/final_test_metrics.json`.")
    return "\n".join(rows)


def unseen_period() -> str:
    u = load("matched_fpr_unseen.json")["models"]
    targets = ["0.001", "0.005", "0.01"]
    rows = ["| Model | " + " | ".join(f"threshold set for {pct(float(t), 1)} in-period false alarms" for t in targets) + " |",
            "|---|" + "---|" * len(targets)]
    for spec in MODEL_SPECS.values():
        e = u.get(spec.result_key)
        if not e:
            rows.append(f"| `{spec.id}` | " + " | ".join("not evaluated" for _ in targets) + " |")
            continue
        cells = [f"{pct(e[t]['unseen_day_fpr'], 1)} {ci(e[t]['ci95'], lambda v: pct(v, 1))}" for t in targets]
        rows.append(f"| `{spec.id}` | " + " | ".join(cells) + " |")
    rows.append("")
    rows.append("Share of benign flows from a capture period that is not in the training file that raise an alarm "
                "(95% CI over groups). Source `results/matched_fpr_unseen.json`.")
    return "\n".join(rows)


def out_of_scope() -> str:
    o = load("out_of_scope_probe.json")["models"]
    first = o[MODEL_SPECS["xgb_shipped_cfg"].result_key]
    names = list(first)
    rows = ["| Model | " + " | ".join(f"{n} (n={first[n]['n']:,})" for n in names) + " |", "|---|" + "---|" * len(names)]
    for spec in MODEL_SPECS.values():
        e = o[spec.result_key]
        rows.append(f"| `{spec.id}` | " + " | ".join(pct(e[n]["flagged"]["point"], 1) for n in names) + " |")
    rows.append("")
    rows.append("Share of flows of classes the models were not trained on that are flagged as some threat. "
                "Source `results/out_of_scope_probe.json`.")
    return "\n".join(rows)


def hard_protocols() -> str:
    hard = [json.loads(line) for line in (R / "hard_protocols.jsonl").read_text().splitlines() if line.strip()]
    xgb = {r["protocol"]: r for r in hard if r["model"] == "best_xgb"}
    base = xgb["standard_chunk_holdout"]["metrics"]["macro_f1"]
    rows = ["| Protocol (tuned XGBoost #4, not served) | Macro-F1 [95% CI] | Change vs standard hold-out |", "|---|---|---|"]
    for proto, r in xgb.items():
        f1 = r["metrics"]["macro_f1"]
        rows.append(f"| `{proto}` | {f1:.4f} {ci(r['ci95']['macro_f1'], lambda v: f'{v:.3f}')} | {f1 - base:+.4f} |")
    rows.append("")
    rows.append("`loso:X` = trained without attack variant X. These runs exist only for tuned XGBoost #4, the MLP and the "
                "1D-CNN, not for the four served models. Source `results/hard_protocols.jsonl`.")
    return "\n".join(rows)


def gas() -> str:
    g = json.loads((ROOT / "docs" / "gas_benchmark.json").read_text())
    rows = [f"Measured {g['measured_on']} at commit `{g['git_commit']}` on {g['node']}, "
            f"{g['transactions_per_scenario']} transactions or requests per scenario "
            "(`scripts/benchmark_gas.py`, raw numbers in `docs/gas_benchmark.json`).", "",
            f"- Deployment: {g['gas']['deploy']:,} gas; `addWriter`: {g['gas']['addWriter']:,} gas", "",
            "| `logRecord` variant | gas min | gas median | gas max | write latency median (ms) | write latency p95 (ms) |",
            "|---|---:|---:|---:|---:|---:|"]
    for k, v in g["gas"]["logRecord"].items():
        lat = g["chain_write_latency_ms"][k]
        rows.append(f"| {k} | {v['min']:,} | {v['median']:,.0f} | {v['max']:,} | {lat['median']} | {lat['p95']} |")
    rows += ["", "| `POST /predict` scenario (in-process client) | median (ms) | p95 (ms) |", "|---|---:|---:|"]
    for k, v in g["api_predict_latency_ms"].items():
        rows.append(f"| {k} | {v['median']} | {v['p95']} |")
    rows.append("")
    rows.append("Gas is as charged by the EVM; no price is given because none was measured. Latency comes from a local "
                "development node, so it shows the cost of the code path, not of a public network.")
    return "\n".join(rows)


BLOCKS = {"models": models_test_fold, "unseen": unseen_period, "outofscope": out_of_scope,
          "hard": hard_protocols, "gas": gas}


def render() -> dict:
    return {k: f() for k, f in BLOCKS.items()}


def block_pattern(name: str):
    return re.compile(rf"(<!-- BEGIN:{name} -->\n)(.*?)(<!-- END:{name} -->)", re.S)


if __name__ == "__main__":
    out = render()
    if "--write" in sys.argv:
        readme = (ROOT / "README.md").read_text()
        for name, text in out.items():
            readme, n = block_pattern(name).subn(lambda m: m.group(1) + text + "\n" + m.group(3), readme)
            if n != 1:
                raise SystemExit(f"README marker block '{name}' not found exactly once")
        (ROOT / "README.md").write_text(readme)
        print("README tables updated")
    else:
        for name, text in out.items():
            print(f"<!-- BEGIN:{name} -->\n{text}\n<!-- END:{name} -->\n")
