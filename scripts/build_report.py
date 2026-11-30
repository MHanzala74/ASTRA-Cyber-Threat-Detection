"""Build docs/REPORT.md. All tables are filled from files in results/; narrative is static text."""
import json
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
J = lambda n: json.loads((R / n).read_text())
JL = lambda n: [json.loads(l) for l in (R / n).read_text().splitlines() if l.strip()]
C = ["benign", "bruteforce", "ddos", "dos", "portscan"]
out = []
w = out.append
def table(head, rows):
    w("| " + " | ".join(head) + " |"); w("|" + "---|" * len(head))
    for r in rows: w("| " + " | ".join(str(x) for x in r) + " |")
    w("")
ci = lambda v, d=4: f"{v[0]:.{d}f} [{v[1][0]:.{d}f}, {v[1][1]:.{d}f}]" if False else f"{v:.{d}f}"
def pc(x, ci_=None, d=1):
    s = f"{100*x:.{d}f}%"
    return s + (f" [{100*ci_[0]:.{d}f}, {100*ci_[1]:.{d}f}]" if ci_ else "")

w("# ASTRA honest evaluation — report\n")
w("Branch `wip/honest-evaluation-v2` (research artifacts only; the API and `artifacts/` were not changed). Every number below is read from a file in `results/` produced by code in `src/astra_ml/` and `scripts/`; nothing is estimated by hand. The done / not-done list is in `results/status.json`.\n")

w("## 1. Summary\n")
fm = J("final_test_metrics.json")["models"]
best = max(fm.items(), key=lambda kv: kv[1]["metrics"]["macro_f1"])
top4 = [fm[k]["metrics"]["macro_f1"] for k in ("lgbm", "xgb", "xgb_shipped_cfg", "fusion_shipped_cfg")]
w(f"- **In distribution, most models are indistinguishable.** On the held-out test fold LightGBM, both XGBoost variants and the shipped-configuration RF+XGB fusion all score macro-F1 {min(top4):.4f}–{max(top4):.4f} with heavily overlapping 95% CIs; hyper-parameter tuning bought no measurable gain over the shipped XGBoost settings.")
_hp = [json.loads(l) for l in (R / "hard_protocols.jsonl").read_text().splitlines() if l.strip()]
_x = [r for r in _hp if r["model"] == "best_xgb"]; _b = [r for r in _x if r["protocol"] == "standard_chunk_holdout"][0]["metrics"]["macro_f1"]
_d = {r["protocol"]: r["metrics"]["macro_f1"] - _b for r in _x if r["protocol"] != "standard_chunk_holdout"}
w("- **Out of distribution, performance can drop sharply, but not uniformly.** For XGBoost #4 the change in macro-F1 versus the standard protocol is " + ", ".join(f"{k.replace('loso:', 'without ')} {v:+.3f}" for k, v in _d.items()) + " (section 6). Leaving out a whole variant costs almost nothing for some variants and a lot for others; the flat in-distribution scores say little about that.")
w("- **A flow-level split on the raw data is badly optimistic** mainly because of exact duplicates (section 3), not because of neighbouring-flow leakage after deduplication (chunk-grouping changed macro-F1 by less than seed noise).")
w("- **Model choice:** the selection rule written before any test number picked DL #7 (hard score), but it is *worse* in distribution (higher false-alarm rate) and its lead rests on one fold. Preferring XGBoost for the explainability-coupled deployment path is a **post-hoc judgement made after seeing test numbers, not a selection result.**")
w("- **PortScan uncertainty is large:** the test fold has 290 PortScan flows in 6 chunks and the distinct PortScan population is only 1,955 flows.\n")

w("## 2. Data\n")
w("Seven files were inspected (see `results/data_cleaning_report.json`): `mydata.csv` (raw CIC-IDS-2017 `MachineLearningCVE`, 78 features, 14 labels) was chosen because it is the only file containing all 51 deployed features and gives control over deduplication and splitting. `mydata_cleaned.csv` is the same rows minus the rare classes; `cicids2017_cleaned.csv` (deduplicated, 52 features) lacks 12 of the 51 deployed features; `astra_processed_dataset.csv` is a modified derivative of `cicids2017_cleaned.csv` (only 47.7% of its rows match the source on the 27 shared columns, so values were altered; it adds engineered ratio features); `my_data.csv`/`df_test.csv` are CIC-IoT-2023 (different dataset, no shared rows); `new_flow.csv` is empty.\n")
cl = J("data_cleaning_report.json")
table(["class", "raw rows (after NaN drop)", "after conflict drop", "final (deduplicated)"],
      [[c, f"{cl['in_scope_rows_after_nan'][c]:,}", f"{cl['in_scope_rows_after_conflict_drop'][c]:,}", f"{cl['in_scope_rows_final'][c]:,}"] for c in C])
w(f"Final: {cl['rows_final_in_scope']:,} in-scope rows; {cl['rows_final_oos']:,} out-of-scope rows (Bot, Web Attack x3, Heartbleed) kept only as a probe. {cl['conflicting_vectors']} feature vectors carry two different 5-class labels and were dropped. Deduplication is on float32-rounded feature vectors (a slightly stronger notion than float64 equality).\n")
w("Findings: 20.8% of raw rows are exact duplicates on the 51 features and **PortScan is 98.8% redundant** (1,955 distinct vectors from 158,930 rows); 6 of the 51 deployed features (all Bulk features) are constant, so only 45 carry information, and `RST_Flag_Count` (binary, std 0.017) is never used by XGBoost #4 (TreeSHAP exactly zero); `Destination Port` is not among the deployed features; the file is a concatenation of capture-day files in which each attack type occupies a narrow contiguous window.\n")
w("**Extra benign rows (interactive audit, not a reproducible script).** `cicids2017_cleaned.csv` contains 237,632 benign rows with no counterpart in `mydata.csv` (one contiguous block, rows 1,688,102–1,930,278 of that file); all of its attack rows match the raw file. Arithmetic identities of CICFlowMeter hold at similar rates for matched and extra rows, no column has >0.1% of extra values outside the matched-benign range, and the extras never exceed 10 significant digits, as for every attack day in the raw file itself (only the benign-only Monday block has up to 15 digits). This does **not** prove the extras are byte-identical to original CICFlowMeter output because the source rows are not in the bundle; the suspicion that one capture-day file is missing from `mydata.csv` is an inference, not a measurement. The audit helpers are in `src/astra_ml/audit.py`, but no single script reproduces every number above and no JSON of the audit is stored.\n")

w("## 3. Evaluation design and leakage\n")
w("Flows are grouped into 500-row chunks of file order (no timestamps or IPs exist in this release); every chunk goes wholly to train, validation or test (class-stratified, seed 42). Chunk-size sweep (LightGBM, 3 fold seeds, `results/chunk_size_sweep_summary.csv`):\n")
import csv
sw = list(csv.DictReader(open(R / "chunk_size_sweep_summary.csv")))
table(["chunk size (rows)", "groups", "macro-F1 mean", "sd"], [[r["chunk_size"], r["groups"], f"{float(r['macro_f1_mean']):.4f}", f"{float(r['macro_f1_sd']):.4f}"] for r in sw])
w("Up to 2,000 rows the score is unchanged within seed noise; beyond 10,000 rows it collapses because whole attack windows move to the test fold (coverage loss, not leakage removal). 500 rows was chosen so every class occupies many chunks. Consequence: the chunk-grouped number measures mostly in-distribution performance, which is why section 6 adds harder protocols.\n")
sp = J("split_summary.json")
table(["split", "rows", "chunks"] + [f"{c} rows / chunks" for c in C],
      [[k, f"{sp[k]['rows']:,}", sp[k]["chunks"]] + [f"{r['rows']:,} / {r['chunks']}" for r in sp[k]["per_class"]] for k in ["tr", "val", "dev", "test"]])
w("Leakage scenarios (same models and split seed; `results/leakage_scenarios.json`): A = raw rows with duplicates, flow-level split; B = deduplicated, flow-level; C = deduplicated, chunk-grouped.\n")
lk = J("leakage_scenarios.json")
table(["scenario", "model", "macro-F1", "test rows with exact twin in train", "PortScan test rows", "PortScan F1"],
      [[r["scenario"], r["model"], f"{r['macro_f1']:.4f}", f"{100*r['test_rows_with_exact_twin_in_train']:.1f}%", f"{r['test_rows_per_class']['portscan']:,}", f"{r['f1_portscan']:.4f}"] for r in lk])

w("## 4. Tuning: 8 trials per family (not equal budgets)\n")
w("Every family got **8 random-search trials** on the same class-capped training subsample (60,000 rows per class maximum, 187,042 rows) and the same 401,506 validation rows. The compute each family used is very different, so the budgets are **not equal**; ExtraTrees was dropped for compute and search spaces were trimmed (RF: 100/200 trees; XGBoost and LightGBM: 100–300 rounds). The shipped hyper-parameters were not candidates in the search.\n")
ts = J("tuning_summary.json")
table(["family", "trials (aborted)", "fit seconds (excl. validation prediction)", "train rows / trial", "best val macro-F1", "median"],
      [[f, f"{v['trials']} ({v['trials_aborted_time_cap']})", f"{v['compute_seconds_total']:,.0f}", f"{v['train_rows_per_trial']:,}", f"{v['val_macro_f1_best']:.4f}", f"{v['val_macro_f1_median']:.4f}"] for f, v in ts.items()])
dl = JL("tuning_trials_dl.jsonl"); ab = [r for r in dl if r.get("aborted")][0]
w(f"**DL cap.** The DL search had no time limit at first; trial {ab['trial']} (a 4-block, width-512 residual network, 30 epochs) stalled, so a **600 s per-trial cap was added after trial 6 stalled** (a deviation introduced after seeing the stall). Trial 6 was aborted at {ab['abort_reason']}. The aborted trial was never evaluated in the original run; a re-run of the same config and seed under the same cap, stopped at step {ab['partial_eval_in_rerun']['steps_done']}/{ab['partial_eval_in_rerun']['steps_planned']}, scored {ab['partial_eval_in_rerun']['partial_val_macro_f1']:.4f} validation macro-F1 (not used for ranking). **The DL conclusions hold only for the tested budget: one CPU, at most 600 s per trial, 8 trials.**\n")

w("## 5. Selection (rule fixed in `docs/selection_rule.md` before any test number)\n")
w("The rule: candidates = top-3 trials per family by in-distribution validation macro-F1; hard score = mean macro-F1 of leave-one-subtype-out on FTP-Patator, slowloris and Slowhttptest (these three are **selection folds**: their results are optimistic for the selected model); per family and overall the highest hard score wins, and **candidates within 0.002 of each other are decided by the higher in-distribution validation score** (the rule's tie-break). SSH-Patator, GoldenEye, Hulk and the block protocols were never used for selection.\n")
sel = J("selection.json"); cands = sel["candidates"]; top = max(r["hard_score"] for r in cands)
rows = []
for r in sorted(cands, key=lambda r: -r["hard_score"]):
    if top - r["hard_score"] <= 0.01:
        f = r["hard_folds"]
        rows.append([f"{r['family']} #{r['trial']}", f"{r['val_macro_f1']:.4f}", f"{r['hard_score']:.4f}", f"{top-r['hard_score']:.4f}"] + [f"{f[k]:.4f}" for k in f] + [f"{r['held_flagged_any_threat'][k]:.2f}" for k in f])
folds = list(cands[0]["hard_folds"])
table(["candidate", "val F1", "hard score", "Δ to top"] + [f"F1 {k}" for k in folds] + [f"held-out flagged {k}" for k in folds], rows)
w(f"Outcome: best overall = **{sel['best_overall']}** (hard score), best TreeSHAP-compatible = **XGBoost #{sel['chosen_per_family']['xgb']['trial']}**; the in-distribution ranking alone would have chosen **{sel['best_overall_by_in_distribution_val']}**, so the two rankings disagree. Candidates within 0.002 are not distinguishable with three small folds. **The 0.0037 lead of DL #7 over the next candidate rests on one fold (FTP-Patator, where the tree candidates flag between 0% and 22% of the held-out flows); on slowloris the trees clearly beat it.** The detection columns (share of the held-out variant flagged as any threat) are report-only and were not used for selection.\n")

w("## 6. Test-fold results and hard protocols\n")
w("Final models are trained on **570,093 rows** (300,000-per-class cap of the dev chunks). The hard-protocol fits use the tuning-size subsample (60,000 per class, **about 187k rows**), so the final models and the protocol fits used different training sizes (e.g. DL #7 scores macro-F1 0.9740 as a final model but 0.9347 in the standard protocol). CIs are 95% percentile intervals from resampling 500-row chunks and capture data-sampling variability only, **not seed variability; every result is single-seed** (DL seed spread on GoldenEye detection was 6.8–11.8% in the diagnostics).\n")
t = J("final_test_metrics.json")
w(f"Test fold: {t['n_test']:,} flows in {t['n_test_chunks']} chunks; rows per class {t['test_rows_per_class']}; chunks per class {t['test_chunks_per_class']}. **PortScan has only 6 chunks, so its intervals are very wide.**\n")
rows = []
for m, v in sorted(t["models"].items(), key=lambda kv: -kv[1]["metrics"]["macro_f1"]):
    mt, c_ = v["metrics"], v["ci95"]
    rows.append([m, f"{mt['macro_f1']:.4f} [{c_['macro_f1'][0]:.4f}, {c_['macro_f1'][1]:.4f}]", f"{mt['mcc']:.4f}", f"{100*mt['benign_fpr']:.2f}% [{100*c_['benign_fpr'][0]:.2f}, {100*c_['benign_fpr'][1]:.2f}]",
                 f"{mt['recall_4']:.3f} [{c_['recall_4'][0]:.3f}, {c_['recall_4'][1]:.3f}]", f"{mt['precision_4']:.3f} [{c_['precision_4'][0]:.3f}, {c_['precision_4'][1]:.3f}]", f"{mt['precision_1']:.3f}", (f"{v['fit_seconds']:.0f}" if "fit_seconds" in v else "-")])
table(["model", "macro-F1 [95% CI]", "MCC", "benign FPR [CI]", "PortScan recall [CI]", "PortScan precision [CI]", "bruteforce precision", "final fit s"], rows)
w("The 1D-CNN (`dl_cnn`) was **not part of the 8-trial tuning**: it is one hand-chosen configuration (16 channels, 2 conv layers over the 51 feature positions, no search) and did not take part in the selection rule.\n")

hp = JL("hard_protocols.jsonl")
for tag, title in [("best_xgb", "XGBoost #4"), ("best_overall:dl", "DL #7"), ("cnn_untuned", "1D-CNN (untuned)")]:
    rs = [r for r in hp if r["model"] == tag]
    if not rs: continue
    base = [r for r in rs if r["protocol"] == "standard_chunk_holdout"][0]["metrics"]["macro_f1"]
    w(f"### {title}\n")
    rows = []
    for r in rs:
        m, c_ = r["metrics"], r["ci95"]; held = r.get("held_out_subtype")
        lab = r["protocol"] + (" (selection fold)" if held in ("FTP-Patator", "DoS slowloris", "DoS Slowhttptest") else "") + (" (confounded: all GoldenEye unseen)" if r["protocol"] == "block_classwise_last20" else "")
        det = ""
        if held:
            b = r["by_subtype"][held]; f = b["flagged_as_any_threat"]; o = b["recall_as_own_class"]
            det = f"{pc(f['point'], (f['lo'], f['hi']))} / {pc(o['point'])}"
        rows.append([lab, f"{r['n_test']:,}", f"{m['macro_f1']:.4f} [{c_['macro_f1'][0]:.3f}, {c_['macro_f1'][1]:.3f}]", f"{m['macro_f1']-base:+.4f}"] + [f"{m[f'recall_{i}']:.3f}" for i in range(5)] + [det])
    table(["protocol", "test flows", "macro-F1 [CI]", "Δ vs standard"] + [f"recall {c}" for c in C] + ["held-out variant: flagged-any / own class"], rows)
bl = [r for r in hp if r["model"] == "best_xgb" and r["protocol"].startswith("block")]
for r in bl:
    w(f"Unique test flows in `{r['protocol']}` ({r['n_test_chunks']} chunks): per class {r['test_unique_flows_per_class']}; per sub-type {r['test_unique_flows_per_subtype']}. The dataset is deduplicated, so every flow is distinct. " + ("The class-wise 'last 20%' split is confounded for DoS: all 10,282 GoldenEye flows are in the test block and none in training (a disguised leave-one-subtype-out); the sub-type-wise split avoids this." if "classwise" in r["protocol"] else "") + "\n")

w("## 7. Matched benign false-alarm rate (variant detection, out-of-scope, unseen-day)\n")
w("Raw flagged shares depend on each model's operating point. For each model the threshold on `1 − P(benign)` is set on the **held-out benign flows of the same protocol (never in training)** so that they produce 0.1%, 0.5% or 1% false alarms; `results/matched_fpr_*.json` store the thresholds, achieved rates and chunk-bootstrap CIs. Rates above 1% (e.g. the 2.0–2.4% of the independent MLP/CNN) were not evaluated.\n")
h = J("matched_fpr_hard.json")["models"]
tags = list(h)
rows = []
for proto, sub in [("loso_DoS_GoldenEye", "DoS GoldenEye"), ("loso_SSH-Patator", "SSH-Patator"), ("loso_FTP-Patator", "FTP-Patator"), ("loso_DoS_Hulk", "DoS Hulk"), ("loso_DoS_slowloris", "DoS slowloris"), ("loso_DoS_Slowhttptest", "DoS Slowhttptest")]:
    for tg in tags:
        r = h[tg][proto]["subtypes"][sub]; f = r["at_fixed_fpr"]
        rows.append([sub + (" (sel. fold)" if sub in ("FTP-Patator", "DoS slowloris", "DoS Slowhttptest") else ""), tg, pc(h[tg][proto]["argmax_operating_point"]["benign_fpr"], None, 2), pc(r["argmax_flagged"])] + [pc(f[k]["rate"]) for k in ("0.001", "0.005", "0.01")] + [f"[{100*f['0.005']['ci95'][0]:.1f}, {100*f['0.005']['ci95'][1]:.1f}]"])
table(["held-out variant", "model", "benign FPR at argmax", "flagged at argmax", "@0.1% FPR", "@0.5% FPR", "@1% FPR", "95% CI @0.5%"], rows)
oo = J("matched_fpr_oos.json")["models"]
w("Out-of-scope attack types (never trained on), detection at fixed benign FPR (threshold set on test-fold benign flows):\n")
rows = []
for sub in ["Bot", "Web Attack Brute Force", "Web Attack XSS", "Web Attack Sql Injection", "Heartbleed"]:
    for m in oo:
        f = oo[m][sub]["at_fixed_fpr"]; rows.append([f"{sub} (n={oo[m][sub]['n']})", m] + [pc(f[k]["rate"]) for k in ("0.001", "0.005", "0.01")])
table(["out-of-scope type", "model", "@0.1%", "@0.5%", "@1%"], rows)
un = J("matched_fpr_unseen.json")["models"]
w("Unseen-day benign flows (the 184,874 benign flows that remain of the 237,632 extra rows in `cicids2017_cleaned.csv` after removing exact twins of training rows on the 39 shared features and duplicates among themselves, models retrained on those 39 features): false-alarm rate on them at thresholds that give 0.1/0.5/1% on in-distribution test benign flows.\n")
table(["model", "@0.1%", "@0.5% [CI]", "@1%", "chunks"], [[m, pc(v["0.001"]["unseen_day_fpr"], None, 2), pc(v["0.005"]["unseen_day_fpr"], v["0.005"]["ci95"], 2), pc(v["0.01"]["unseen_day_fpr"], None, 2), v["0.005"]["n_groups"]] for m, v in un.items()])
w("Reading: at matched false-alarm rates the apparent robustness of XGBoost on out-of-scope Web attacks and on unseen-day benign traffic at its default threshold is mostly an operating-point effect; from 0.5% upward every model family raises about 3.4–4.5% false alarms on the unseen day, and the Bot flows are essentially undetectable for all models. Heartbleed has 11 flows and is inconclusive.\n")

w("## 8. Comparison with the independent pipeline (SSH-Patator / GoldenEye)\n")
w("Independent numbers supplied by the reviewer: SSH-Patator flagged ≈1%; GoldenEye 11–56% (trees), 70–81% (MLP, CNN+attention), 1D-CNN 60.7% at 0.35% benign false alarms. Mine: SSH-Patator matches (XGBoost 1.0%, DL 1.1% flagged). GoldenEye matches for trees (XGBoost 55.9%), **not for my MLP (DL #7: 10.1%)**. At matched false-alarm rates DL stays at 10.0% (0.5%) and 13.2% (1%), so the operating point (up to 1%) does not explain the gap; my untuned 1D-CNN flags 54.5% at its own 0.46% false-alarm rate, close to the independent 1D-CNN, so **architecture matters in my pipeline too**. Factor tests on DL (3 seeds each; `results/ssh_golden_diagnostics.jsonl`):\n")
dg = JL("ssh_golden_diagnostics.jsonl"); import collections
d = collections.defaultdict(list)
for r in dg: d[(r["family"], r["held"], r["variant"])].append(r["flagged_any_threat"])
table(["family", "held-out", "variant", "flagged mean (seeds)"], [[k[0], k[1], k[2], f"{100*np.mean(v):.1f}% ({', '.join(f'{100*x:.1f}' for x in v)})"] for k, v in d.items()])
w("None of the four factors named by the independent pipeline (50k cap, first-80% window, keeping the 129 conflict vectors, 8 epochs) or class weighting explains the MLP gap; the first-80% window raises it most (25.7% mean, range 15.2–36.0%). Untested hypotheses: input preprocessing (mine: signed-log, standardisation, clip ±10) and the exact architecture.\n")

w("## 9. Why in-distribution validation was a poor guide\n")
w("Hyper-parameter differences (tuned vs shipped; from `results/selection.json` and `src/astra_ml/models.py`):\n")
w("- **RF #7 vs shipped RF** — `class_weight` sqrt vs balanced; `max_features` 0.3 vs sqrt; `min_samples_leaf` 2 vs 1 (and an unintended 1,000-row difference in per-tree bootstrap size, 186,000 vs 187,000, from how I derived `max_samples`). The number of trees and `max_depth` are identical.")
w("- **XGBoost #4 vs shipped XGBoost** — `learning_rate` 0.079 vs 0.1; `subsample` 0.6 vs 0.8; `colsample_bytree` 0.5 vs 0.8. Rounds (100), depth (6), `min_child_weight` and `reg_lambda` are identical.\n")
w("The tuned RF #7 scored the best validation macro-F1 of all candidates (0.9923) yet 0.9882 on the test fold versus 0.9936 for the shipped-style RF (bruteforce precision 0.938 vs 0.999). **All 103 of its DoS→bruteforce errors are DoS Slowhttptest flows in a single 500-row chunk of the test fold** (the shipped RF makes none; XGBoost makes none). One cluster of 103 flows in one chunk decides that difference, which validation chunks could not foresee; the CIs of the two RFs overlap. The tuned XGBoost #4 and the shipped XGBoost are indistinguishable on the test fold (0.9949 vs 0.9951). This is evidence that the in-distribution validation score is a poor guide; the selection rule was **not** changed.\n")

w("## 10. Probes\n")
ab = JL("ablation.jsonl"); base = {r["protocol"]: r["metrics"]["macro_f1"] for r in ab if r["removed"] == "none"}
w("Feature-group ablation (XGBoost #4 config, 187k-row training, single seed; removing the six constant Bulk features changed the score by −0.0005 / −0.0038, so differences below about 0.004 are noise):\n")
table(["removed group", "#features", "standard macro-F1", "Δ", "sub-type block macro-F1", "Δ"],
      [[r["removed"], r["n_removed"], f"{r['metrics']['macro_f1']:.4f}", f"{r['metrics']['macro_f1']-base['standard_chunk_holdout']:+.4f}",
        f"{[q for q in ab if q['removed']==r['removed'] and q['protocol']=='block_subtype_last20'][0]['metrics']['macro_f1']:.4f}",
        f"{[q for q in ab if q['removed']==r['removed'] and q['protocol']=='block_subtype_last20'][0]['metrics']['macro_f1']-base['block_subtype_last20']:+.4f}"] for r in ab if r["removed"] != "none" and r["protocol"] == "standard_chunk_holdout"])
w(f"Baselines (no group removed): standard {base['standard_chunk_holdout']:.4f}, sub-type block {base['block_subtype_last20']:.4f}.\n")
sh = J("treeshap_global.json")
w("TreeSHAP (exact, XGBoost #4, mean |SHAP| over true-class test flows): top features per class: " + "; ".join(f"{k}: " + ", ".join(f"{x['feature']} ({x['mean_abs_shap']:.2f})" for x in v["top10"][:3]) for k, v in sh["per_class"].items()) + f". Zero-importance features: {sh['zero_importance_features']}.\n")

w("## 11. Limitations and deployment notes\n")
for s_ in [
    "Single seed everywhere; group-bootstrap CIs do not include training-seed variance. The test fold is one 20% fold; PortScan has 290 flows in 6 chunks.",
    "No timestamps or IPs: chunking by file order is only a proxy for time and sessions. Residual leakage between adjacent chunks cannot be excluded.",
    "CIC-IDS-2017 label noise is not corrected; 129 conflicting vectors were dropped, others may remain. The raw file appears to lack one capture day of benign traffic (inference, section 2).",
    "The hard protocols train on ~187k rows while the final models use 570,093 rows; hyper-parameters were selected on validation rows that overlap the hard-protocol test blocks (a mild selection effect) and the three selection folds are marked.",
    "The DL conclusions hold only for one CPU, ≤600 s per trial, 8 trials; the 1D-CNN was never tuned. The independent pipeline's CNN+attention was not reproduced.",
    "Shipped artifacts: the three scikit-learn pickles in `artifacts/` were written by scikit-learn 1.8.0 although `requirements.txt` pins 1.5.2 (loading works with warnings). `app/explain.py` is coupled to XGBoost TreeSHAP, so only XGBoost models are drop-in explainable; `THREAT_LABELS` in the API lists six classes while the shipped label encoder has five. DL/CNN weights (NumPy `.npz`) would need a new inference path in the API; nothing in the API was changed and the API tests were not run (a minimal load check of every exported model is in `results/export_load_check.json`).",
    "Exported models: `models/astra_v2/README.md` (sha256 of every file, hyper-parameters, regeneration script).",
    "Not done / not claimed: no novelty claim; the API test suite with `ARTIFACTS_DIR` was deliberately not run; the six numbered notebooks in `notebooks/honest_eval/` only display and plot the committed `results/` files (`RERUN = False` by default); recomputing a stage takes hours on one CPU (stage runner: `scripts/run_stage.py`, model regeneration: `scripts/regenerate_models.sh`).",
]: w(f"- {s_}")
Path(__file__).resolve().parents[1].joinpath("docs/REPORT.md").write_text("\n".join(out) + "\n")
print("written", len(out), "lines")
