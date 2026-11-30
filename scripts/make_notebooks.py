"""Create the numbered notebooks in notebooks/honest_eval (then executed with nbclient)."""
import nbformat as nbf
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "notebooks" / "honest_eval"
HEAD = '''import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
REPO = Path.cwd().resolve().parents[1]; sys.path.insert(0, str(REPO / "src"))
R = REPO / "results"; FIG = R / "figures"; FIG.mkdir(exist_ok=True)
J = lambda n: json.loads((R / n).read_text())
JL = lambda n: [json.loads(l) for l in (R / n).read_text().splitlines() if l.strip()]
CLASSES = ["benign", "bruteforce", "ddos", "dos", "portscan"]
RERUN = False   # True recomputes the stage (hours on one CPU); False reads the committed results/ files
'''
NB = {}
NB["01_data_audit_and_cleaning"] = [
("md","# 01 Data audit and cleaning\nWhich of the 7 files to use, and what the cleaning removes. All numbers come from `results/data_cleaning_report.json` (written by `astra_ml.data.prepare`). Set `RERUN = True` and point `ASTRA_RAW_CSV`/the path below at `mydata.csv` to regenerate."),
("code",HEAD+'''if RERUN:
    from astra_ml import data
    data.prepare("data/mydata.csv", "dataset.npz", R / "data_cleaning_report.json")
cl = J("data_cleaning_report.json")
display(pd.DataFrame({"raw (after NaN drop)": cl["in_scope_rows_after_nan"], "after conflict drop": cl["in_scope_rows_after_conflict_drop"], "final (dedup)": cl["in_scope_rows_final"]}))
print("conflicting vectors dropped:", cl["conflicting_vectors"], "| NaN/Inf rows dropped:", sum(cl["dropped_nan_inf_per_subtype"].values()))
print("out-of-scope rows kept as a probe:", cl["oos_rows_final"])'''),
("md","**File choice.** `mydata.csv` is the only file with all 51 deployed features (see `docs/REPORT.md` section 2 for why the other six were rejected). **Duplicates**: the table above shows PortScan collapsing from 158,930 raw rows to 1,955 distinct vectors."),
("code",'''raw = pd.Series(cl["raw_per_subtype"]); final = pd.Series(cl["in_scope_final_per_subtype"])
df = pd.DataFrame({"raw rows": raw, "final in-scope rows": final}).fillna(0).astype(int); df["kept %"] = (100*df["final in-scope rows"]/df["raw rows"]).round(1)
display(df)
ax = df["kept %"].plot.barh(figsize=(6,4), title="share of raw rows kept after cleaning"); plt.tight_layout(); plt.savefig(FIG/"01_kept_share.png", dpi=120); plt.show()'''),
]
NB["02_splits_and_leakage"] = [
("md","# 02 Splits and leakage\nChunk-size sweep (LightGBM, 3 seeds), the 500-row chunk split, and the three leakage scenarios (A raw/random, B dedup/random, C dedup/chunked)."),
("code",HEAD+'''sw = pd.read_csv(R/"chunk_size_sweep_summary.csv"); display(sw)
fig, ax = plt.subplots(figsize=(6,3.5)); ax.errorbar(range(len(sw)), sw.macro_f1_mean, yerr=sw.macro_f1_sd, marker="o"); ax.set_xticks(range(len(sw))); ax.set_xticklabels(sw.chunk_size)
ax.set_xlabel("chunk size (rows); 1 = flow-level split"); ax.set_ylabel("macro-F1"); plt.tight_layout(); plt.savefig(FIG/"02_chunk_sweep.png", dpi=120); plt.show()'''),
("code",'''sp = J("split_summary.json")
display(pd.DataFrame([{"split": k, "rows": sp[k]["rows"], "chunks": sp[k]["chunks"], **{f"{r['class']} rows/chunks": f"{r['rows']}/{r['chunks']}" for r in sp[k]["per_class"]}} for k in ["tr","val","dev","test"]]))
lk = pd.DataFrame(J("leakage_scenarios.json"))[["scenario","model","macro_f1","test_rows_with_exact_twin_in_train","f1_portscan"]]; display(lk)'''),
("md","Reading: flow-level vs chunk-grouped scores differ by less than seed noise once duplicates are removed; scenario A is optimistic because ~23% of its test rows have an exact twin in training (99% for PortScan)."),
]
NB["03_tuning_and_selection"] = [
("md","# 03 Tuning and selection\n8 trials per family (budgets are **not** equal: see compute column). The rule is in `docs/selection_rule.md`; the decision `results/selection.json` was saved before any test-fold number. The 600 s DL cap was added after DL trial 6 stalled."),
("code",HEAD+'''ts = pd.DataFrame(J("tuning_summary.json")).T[["trials","trials_aborted_time_cap","compute_seconds_total","train_rows_per_trial","val_macro_f1_best","val_macro_f1_median"]]; display(ts)
tr = pd.DataFrame(JL("tuning_trials.jsonl") + JL("tuning_trials_dl.jsonl")); tr = tr[~tr.get("aborted", False).fillna(False).astype(bool)]
ax = tr.boxplot(column="val_macro_f1", by="family", figsize=(6,4)); plt.suptitle(""); plt.ylabel("validation macro-F1"); plt.tight_layout(); plt.savefig(FIG/"03_tuning_boxplot.png", dpi=120); plt.show()'''),
("code",'''sel = J("selection.json"); top = max(r["hard_score"] for r in sel["candidates"])
rows = [{"candidate": f"{r['family']} #{r['trial']}", "val F1": r["val_macro_f1"], "hard score": r["hard_score"], **{f"F1 {k}": v for k, v in r["hard_folds"].items()}, **{f"flagged {k}": v for k, v in r["held_flagged_any_threat"].items()}} for r in sorted(sel["candidates"], key=lambda r: -r["hard_score"]) if top - r["hard_score"] <= 0.01]
display(pd.DataFrame(rows).round(4))
print("best overall:", sel["best_overall"], "| by in-distribution validation alone:", sel["best_overall_by_in_distribution_val"], "| rankings disagree:", sel["rankings_disagree"])
print("tie-break (rule): candidates within 0.002 of each other -> higher in-distribution validation score")'''),
("md","The hard-score lead of DL #7 (0.0037) rests on one fold (FTP-Patator). FTP-Patator, slowloris and Slowhttptest are **selection folds**."),
]
NB["04_final_evaluation"] = [
("md","# 04 Final test-fold evaluation\nFinal models trained on 570,093 rows; 95% CIs by resampling 500-row chunks (data-sampling variability only; single seed). PortScan has 290 test flows in 6 chunks."),
("code",HEAD+'''t = J("final_test_metrics.json"); print({k: t[k] for k in ["n_test","n_test_chunks","test_rows_per_class","test_chunks_per_class"]})
rows = [{"model": m, "macro_f1": v["metrics"]["macro_f1"], "lo": v["ci95"]["macro_f1"][0], "hi": v["ci95"]["macro_f1"][1], "benign_fpr": v["metrics"]["benign_fpr"], "portscan_recall": v["metrics"]["recall_4"], "portscan_precision": v["metrics"]["precision_4"], "bruteforce_precision": v["metrics"]["precision_1"]} for m, v in t["models"].items()]
df = pd.DataFrame(rows).sort_values("macro_f1"); display(df.round(4))
fig, ax = plt.subplots(figsize=(7,4)); ax.errorbar(df.macro_f1, range(len(df)), xerr=[df.macro_f1-df.lo, df.hi-df.macro_f1], fmt="o"); ax.set_yticks(range(len(df))); ax.set_yticklabels(df.model); ax.set_xlabel("macro-F1 (95% group-bootstrap CI)"); plt.tight_layout(); plt.savefig(FIG/"04_forest.png", dpi=120); plt.show()'''),
("code",'''fig, axs = plt.subplots(1, 2, figsize=(10,4))
for ax, m in zip(axs, ["xgb", "dl"]):
    cm = np.array(t["models"][m]["confusion"]); ax.imshow(np.log10(cm+1)); ax.set_title(m + " (log10 counts)"); ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels(CLASSES, rotation=45); ax.set_yticklabels(CLASSES)
    for i in range(5):
        for j in range(5): ax.text(j, i, cm[i,j], ha="center", va="center", fontsize=7, color="w")
plt.tight_layout(); plt.savefig(FIG/"04_confusion.png", dpi=120); plt.show()'''),
("md","The 1D-CNN (`dl_cnn`) was **not part of the 8-trial tuning** (one hand-chosen configuration). Preferring XGBoost for the explainability-coupled path is a post-hoc judgement after seeing these numbers, not a selection result."),
]
NB["05_hard_protocols_and_matched_fpr"] = [
("md","# 05 Hard protocols and matched false-alarm rate\nLeave-one-subtype-out, class-wise last 20% (confounded: all GoldenEye unseen) and sub-type-wise last 20%. Hard-protocol fits use ~187k training rows (final models: 570,093). Detection is also reported at fixed benign false-alarm rates; thresholds are set on held-out benign flows of the same protocol."),
("code",HEAD+'''hp = JL("hard_protocols.jsonl"); rows = []
for r in hp:
    base = [x for x in hp if x["model"] == r["model"] and x["protocol"] == "standard_chunk_holdout"][0]["metrics"]["macro_f1"]
    rows.append({"model": r["model"], "protocol": r["protocol"], "test flows": r["n_test"], "macro_f1": r["metrics"]["macro_f1"], "lo": r["ci95"]["macro_f1"][0], "hi": r["ci95"]["macro_f1"][1], "drop vs standard": r["metrics"]["macro_f1"] - base, "benign_fpr": r["metrics"]["benign_fpr"]})
df = pd.DataFrame(rows); display(df.round(4))
piv = df.pivot(index="protocol", columns="model", values="macro_f1"); piv.plot.barh(figsize=(8,5)); plt.xlabel("macro-F1"); plt.tight_layout(); plt.savefig(FIG/"05_hard_protocols.png", dpi=120); plt.show()
for r in hp:
    if r["model"] == "best_xgb" and r["protocol"].startswith("block"): print(r["protocol"], "unique flows per class:", r["test_unique_flows_per_class"], "| per sub-type:", r["test_unique_flows_per_subtype"])'''),
("code",'''h = J("matched_fpr_hard.json")["models"]; rows = []
for tg, d in h.items():
    for proto, v in d.items():
        if not proto.startswith("loso"): continue
        for sub, s in v["subtypes"].items():
            if proto.replace("loso_", "").replace("_", " ") != sub: continue
            f = s["at_fixed_fpr"]; rows.append({"model": tg, "held-out variant": sub, "benign FPR at argmax": v["argmax_operating_point"]["benign_fpr"], "flagged at argmax": s["argmax_flagged"], "@0.1% FPR": f["0.001"]["rate"], "@0.5% FPR": f["0.005"]["rate"], "@1% FPR": f["0.01"]["rate"]})
display(pd.DataFrame(rows).round(3))'''),
("md","Reading: at matched false-alarm rates the DL MLP stays far below XGBoost and the untuned CNN on GoldenEye, so the operating point does not explain the gap to the independent MLP result (rates above 1% were not evaluated). CNN and DL results are single-seed."),
]
NB["06_probes_export_and_report"] = [
("md","# 06 Probes, export and report\nOut-of-scope attack types and the unseen-day benign probe at matched false-alarm rates, feature ablation, TreeSHAP, and the exported models (`models/astra_v2/`)."),
("code",HEAD+'''oo = J("matched_fpr_oos.json")["models"]; rows = []
for m, d in oo.items():
    for sub, v in d.items(): rows.append({"model": m, "type": sub, "n": v["n"], **{f"@{k}": v["at_fixed_fpr"][k]["rate"] for k in ("0.001","0.005","0.01")}})
display(pd.DataFrame(rows).pivot(index="type", columns="model", values="@0.005").round(3).rename_axis("detection @0.5% benign FPR"))
un = J("matched_fpr_unseen.json")["models"]; display(pd.DataFrame({m: {f"@{k}": v[k]["unseen_day_fpr"] for k in ("0.001","0.005","0.01")} for m, v in un.items()}).T.round(4).rename_axis("unseen-day false-alarm rate at thresholds giving 0.1/0.5/1% in distribution"))'''),
("code",'''ab = pd.DataFrame([{"removed": r["removed"], "protocol": r["protocol"], "macro_f1": r["metrics"]["macro_f1"]} for r in JL("ablation.jsonl")]); display(ab.pivot(index="removed", columns="protocol", values="macro_f1").round(4))
sh = J("treeshap_global.json"); print("zero-importance features:", sh["zero_importance_features"])
for k, v in sh["per_class"].items(): print(k, [(x["feature"], round(x["mean_abs_shap"], 2)) for x in v["top10"][:5]])'''),
("code",'''lc = J("export_load_check.json"); print("class order ok:", lc["class_order_ok"], "| true labels:", lc["true_labels"])
for k, v in lc["models"].items(): print(k, v["predicted"])
print(); print((REPO/"models"/"astra_v2"/"README.md").read_text()[:1500])'''),
("md","The full write-up is `docs/REPORT.md` (generated by `scripts/build_report.py` from `results/`)."),
]
for name, cells in NB.items():
    nb = nbf.v4.new_notebook(); nb.cells = [nbf.v4.new_markdown_cell(c) if k == "md" else nbf.v4.new_code_cell(c) for k, c in cells]
    nbf.write(nb, OUT / f"{name}.ipynb")
print("notebooks:", list(NB))
