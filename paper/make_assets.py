#!/usr/bin/env python3
"""Generate every number, table and figure of the paper from results/ and docs/.

Nothing is typed by hand: paper/main.tex only uses the macros written to
paper/generated/numbers.tex and the tables/figures produced here.
Usage:  python paper/make_assets.py
"""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R, D, OUT = ROOT / "results", ROOT / "docs", Path(__file__).resolve().parent / "generated"
FIG = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

J = lambda p: json.loads(Path(p).read_text())
JL = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
N = {}                                           # macro name -> text (letters only in names)


def put(name, val):
    assert name.isalpha(), name
    N[name] = val


def thou(x): return f"{int(round(x)):,}"
def f4(x): return f"{x:.4f}"
def f3(x): return f"{x:.3f}"
def p1(x): return f"{100 * x:.1f}"               # fraction -> percent text, no % sign
def p2(x): return f"{100 * x:.2f}"
def sgn4(x): return f"{x:+.3f}".replace("-", "$-$")
def tex_us(s): return s.replace("_", r"\_")


def write_rows(path, rows):
    """Table body: rows joined by a LaTeX row break, NO terminator after the last row (main.tex adds it)."""
    BR = chr(92) * 2
    clean = [r.rstrip().removesuffix(BR).rstrip() for r in rows]
    Path(path).write_text((" " + BR + "\n").join(clean) + "\n")


# ------------------------------------------------------------------ data cleaning
cl = J(R / "data_cleaning_report.json")
nan_tot = sum(cl["in_scope_rows_after_nan"].values())
put("nRawRows", thou(cl["rows_raw"]))
put("nFinalRows", thou(cl["rows_final_in_scope"]))
put("nOosRows", thou(cl["rows_final_oos"]))
put("nConflict", thou(cl["conflicting_vectors"]))
put("pctCleanRemoved", p1(1 - cl["rows_final_in_scope"] / nan_tot))
pr, pf = cl["raw_per_subtype"]["PortScan"], cl["in_scope_rows_final"]["portscan"]
put("nPortRaw", thou(pr)); put("nPortFinal", thou(pf)); put("pctPortRedundant", p1(1 - pf / pr))

sp = J(R / "split_summary.json")
put("chunkSize", thou(sp["chunk_size"]))
fm = J(R / "final_test_metrics.json")
put("nTestRows", thou(fm["n_test"])); put("nTestChunks", thou(fm["n_test_chunks"]))
put("nPortTestRows", thou(fm["test_rows_per_class"]["portscan"]))
put("nPortTestChunks", thou(fm["test_chunks_per_class"]["portscan"]))
M = fm["models"]
put("nTrainFinal", thou(M["xgb"]["n_train"]))

hp = JL(R / "hard_protocols.jsonl")
fit = [r["n_train_fit"] for r in hp if r["protocol"] == "standard_chunk_holdout"]
put("nFitProtoLo", thou(min(fit))); put("nFitProtoHi", thou(max(fit)))

# ------------------------------------------------------------------ leakage + chunk sweep
lk = J(R / "leakage_scenarios.json")
L = {(r["scenario"], r["model"]): r for r in lk}
put("leakAMacro", f4(L["A", "lgbm"]["macro_f1"])); put("leakBMacro", f4(L["B", "lgbm"]["macro_f1"]))
put("leakCMacro", f4(L["C", "lgbm"]["macro_f1"]))
put("leakATwin", p1(L["A", "lgbm"]["test_rows_with_exact_twin_in_train"]))
put("leakAPortRows", thou(L["A", "lgbm"]["test_rows_per_class"]["portscan"]))
put("leakBPortRows", thou(L["B", "lgbm"]["test_rows_per_class"]["portscan"]))
sw = defaultdict(list)
for r in J(R / "chunk_size_sweep.json"): sw[r["chunk_size"]].append(r["macro_f1"])
mean = {k: st.mean(v) for k, v in sw.items()}
sd = {k: st.stdev(v) for k, v in sw.items()}
small = [k for k in sw if k <= 2000]
put("sweepSmallLo", f4(min(mean[k] for k in small))); put("sweepSmallHi", f4(max(mean[k] for k in small)))
put("sweepSmallSd", f4(max(sd[k] for k in small)))
put("sweepTenK", f4(mean[10000])); put("sweepFiftyK", f4(mean[50000])); put("sweepTwoHundredK", f4(mean[200000]))
put("nSweepSeeds", str(len(sw[500])))

# ------------------------------------------------------------------ tuning + selection
ts = J(R / "tuning_summary.json")
put("nTrials", str(ts["xgb"]["trials"]))
for fam, nm in [("lr", "LR"), ("rf", "RF"), ("xgb", "XGB"), ("lgbm", "LGBM"), ("dl", "DL")]:
    put("sec" + nm, thou(ts[fam]["compute_seconds_total"]))
ab = [r for r in JL(R / "tuning_trials_dl.jsonl") if r.get("aborted")][0]
put("dlCapSec", ab["abort_reason"].split("exceeded ")[1].split("s")[0].split(".")[0])
put("dlAbortTrial", str(ab["trial"]))
sel = J(R / "selection.json")
cands = sorted(sel["candidates"], key=lambda c: -c["hard_score"])
put("selHardTop", f4(cands[0]["hard_score"])); put("selLead", f4(cands[0]["hard_score"] - cands[1]["hard_score"]))
put("selTopFam", sel["best_overall_by_hard_score"].upper() if sel["best_overall_by_hard_score"] == "dl" else sel["best_overall_by_hard_score"])
put("selIdFam", sel["best_overall_by_in_distribution_val"].upper())
put("selTieEps", "0.002")  # value stated in docs/selection_rule.md
rf7 = [c for c in cands if c["family"] == "rf" and c["trial"] == 7][0]
put("rfSevenVal", f4(rf7["val_macro_f1"]))

# ------------------------------------------------------------------ in-distribution table
order = [("lgbm", "LightGBM (tuned)"), ("xgb_shipped_cfg", "XGBoost, shipped hyper-params"),
         ("xgb", "XGBoost \\#4 (tuned)"), ("fusion_shipped_cfg", "RF+XGB fusion, shipped"),
         ("rf_shipped_cfg", "Random Forest, shipped"), ("fusion_tuned_rf_xgb", "RF+XGB fusion, tuned"),
         ("rf", "Random Forest \\#7 (tuned)"), ("dl_cnn", "1D-CNN (untuned)"),
         ("dl", "MLP (DL \\#7, tuned)"), ("lr", "Logistic regression")]
rows = []
for k, name in order:
    m, c = M[k]["metrics"], M[k]["ci95"]
    rows.append(f"{name} & {f4(m['macro_f1'])} [{f4(c['macro_f1'][0])}, {f4(c['macro_f1'][1])}] & "
                f"{p2(m['benign_fpr'])} \\\\")
write_rows(OUT / "tab_models.tex", rows)
top4 = [M[k]["metrics"]["macro_f1"] for k in ("lgbm", "xgb", "xgb_shipped_cfg", "fusion_shipped_cfg")]
put("idTopLo", f4(min(top4))); put("idTopHi", f4(max(top4)))
put("idXgbTuned", f4(M["xgb"]["metrics"]["macro_f1"])); put("idXgbShipped", f4(M["xgb_shipped_cfg"]["metrics"]["macro_f1"]))
put("idRfTuned", f4(M["rf"]["metrics"]["macro_f1"])); put("idRfShipped", f4(M["rf_shipped_cfg"]["metrics"]["macro_f1"]))
put("idRfTunedBrutePrec", f3(M["rf"]["metrics"]["precision_1"]))
put("idRfShippedBrutePrec", f3(M["rf_shipped_cfg"]["metrics"]["precision_1"]))
put("idMlp", f4(M["dl"]["metrics"]["macro_f1"])); put("idMlpFpr", p2(M["dl"]["metrics"]["benign_fpr"]))
put("idXgbFpr", p2(M["xgb"]["metrics"]["benign_fpr"]))
put("idLgbmFpr", p2(M["lgbm"]["metrics"]["benign_fpr"]))
put("idLr", f4(M["lr"]["metrics"]["macro_f1"]))
for k, nm in [("lgbm", "Lgbm"), ("xgb", "Xgb"), ("dl", "Mlp")]:
    lo, hi = M[k]["ci95"]["macro_f1"]
    put("ci" + nm + "Lo", f4(lo)); put("ci" + nm + "Hi", f4(hi))
pc = M["xgb"]["ci95"]["recall_4"]
put("portRecLo", f3(pc[0])); put("portRecHi", f3(pc[1]))
cfg = M["dl"]["config"]
put("dlLayers", str(cfg["n_layers"])); put("dlWidth", str(cfg["width"])); put("dlEpochs", str(cfg["epochs"]))
put("xgbRounds", str(M["xgb"]["config"]["n_estimators"])); put("xgbDepth", str(M["xgb"]["config"]["max_depth"]))

# ------------------------------------------------------------------ leakage table
lrows = []
for sc, lab in [("A", "A: raw rows, random"), ("B", "B: dedup., random"), ("C", "C: dedup., chunk-grouped")]:
    for mdl, mn in [("lgbm", "LightGBM"), ("rf_shipped_style", "RF")]:
        r = L[sc, mdl]
        lrows.append(f"{lab} & {mn} & {f4(r['macro_f1'])} & {p1(r['test_rows_with_exact_twin_in_train'])} & "
                     f"{f4(r['f1_portscan'])} \\\\")
write_rows(OUT / "tab_leak.tex", lrows)

# ------------------------------------------------------------------ hard protocols
MODELS = [("best_xgb", "Xgb", "XGBoost \\#4"), ("best_overall:dl", "Mlp", "MLP (DL \\#7)"), ("cnn_untuned", "Cnn", "1D-CNN")]
PROTO = [("standard_chunk_holdout", "Std", "Standard"), ("loso:FTP-Patator", "Ftp", "$-$FTP-Patator*"),
         ("loso:SSH-Patator", "Ssh", "$-$SSH-Patator"), ("loso:DoS Hulk", "Hulk", "$-$DoS Hulk"),
         ("loso:DoS GoldenEye", "Golden", "$-$DoS GoldenEye"), ("loso:DoS slowloris", "Slowloris", "$-$DoS slowloris*"),
         ("loso:DoS Slowhttptest", "Slowhttp", "$-$DoS Slowhttptest*"),
         ("block_classwise_last20", "BlockClass", "Last 20\\%/class (confounded)"),
         ("block_subtype_last20", "BlockSub", "Last 20\\%/sub-type")]
H = {(r["model"], r["protocol"]): r for r in hp}
for mk, mn, _ in MODELS:
    base = H[mk, "standard_chunk_holdout"]["metrics"]["macro_f1"]
    for pk, pn, _l in PROTO:
        r = H[mk, pk]
        put(f"f{mn}{pn}", f4(r["metrics"]["macro_f1"]))
        put(f"d{mn}{pn}", f3(abs(r["metrics"]["macro_f1"] - base)))
        if pk.startswith("loso:"):
            fl = r["by_subtype"][pk.split(":", 1)[1]]["flagged_as_any_threat"]["point"]
            put(f"fl{mn}{pn}", p1(fl))
MK = {"best_xgb": "best_xgb", "best_overall:dl": "best_overall_dl", "cnn_untuned": "cnn_untuned"}
mfh = J(R / "matched_fpr_hard.json")["models"]
for mk, mn, _ in MODELS:
    for pk, pn, _l in PROTO:
        if pk.startswith("loso:"):
            sub = pk.split(":", 1)[1]
            rec = mfh[MK[mk]][pk.replace(":", "_").replace(" ", "_")]["subtypes"][sub]["at_fixed_fpr"]
            put(f"mf{mn}{pn}", p1(rec["0.005"]["rate"]))
diag = JL(R / "ssh_golden_diagnostics.jsonl")
g = defaultdict(list)
for r in diag:
    if r["held"] == "DoS GoldenEye": g[(r["family"], r["variant"])].append(r["flagged_any_threat"])
seeds = g[("dl", "B0_all_rows_except_held")]
put("seedGoldenLo", p1(min(seeds))); put("seedGoldenHi", p1(max(seeds)))
put("nGoldenSeeds", str(len(seeds)))
put("diagDlBest", p1(max(st.mean(v) for (f, _), v in g.items() if f == "dl")))
put("diagXgb", p1(st.mean(g[("xgb", "B0_all_rows_except_held")])))
put("nDiagFactors", str(len({v for (f, v) in g if f == "dl"}) - 1))

# figure: macro-F1 under hard protocols (grayscale-safe: distinct markers + fills)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 9, "axes.linewidth": 0.8, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.45, 3.7))
mk_style = {"best_xgb": ("o", "black", "black"), "best_overall:dl": ("s", "white", "black"), "cnn_untuned": ("^", "0.55", "black")}
ys = list(range(len(PROTO)))[::-1]
for j, (mk, mn, lab) in enumerate(MODELS):
    marker, face, edge = mk_style[mk]
    for y, (pk, pn, _l) in zip(ys, PROTO):
        r = H[mk, pk]; v = r["metrics"]["macro_f1"]; lo, hi = r["ci95"]["macro_f1"]
        yy = y + (1 - j) * 0.24
        ax.plot([lo, hi], [yy, yy], color="black", lw=0.9, zorder=1)
        ax.plot([v], [yy], marker=marker, mfc=face, mec=edge, mew=0.9, ms=4.6, ls="none", zorder=2,
                label=lab.replace('\\#','#') if y == ys[0] else None)
ax.set_yticks(ys); ax.set_yticklabels([l.replace("$-$", "\u2212").replace("\\%", "%") for _, _, l in PROTO], fontsize=9)
ax.set_xlim(0.5, 1.02); ax.set_xlabel("Macro-F1 (95% chunk-bootstrap CI)")
ax.grid(axis="x", ls=":", lw=0.6); ax.set_axisbelow(True)
for sp_ in ("top", "right"): ax.spines[sp_].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.22, 1.0), ncol=3, fontsize=8.5, frameon=False, handletextpad=0.1,
          columnspacing=0.8, borderpad=0.1)
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "fig_hard.pdf"); plt.close(fig)


# held-out variant table: flagged-as-any-threat at argmax / at 0.5% matched FPR
vrows = []
for pk, pn, plab in PROTO:
    if not pk.startswith("loso:"): continue
    cells = [f"{globals()['N'][f'fl{mn}{pn}']} / {globals()['N'][f'mf{mn}{pn}']}" for _, mn, _ in MODELS]
    vrows.append(f"{plab} & " + " & ".join(cells) + " \\\\")
write_rows(OUT / "tab_variants.tex", vrows)

# feature-group ablation (XGBoost #4 config; REPORT: six constant 'bulk' features act as a no-information control)
ab_ = {(r["removed"], r["protocol"]): r["metrics"]["macro_f1"] for r in JL(R / "ablation.jsonl")}
names = sorted({k[0] for k in ab_})
base_s, base_b = ab_[("none", "standard_chunk_holdout")], ab_[("none", "block_subtype_last20")]
dif = {n: (ab_[(n, "standard_chunk_holdout")] - base_s, ab_[(n, "block_subtype_last20")] - base_b) for n in names if n != "none"}
ctrl = [n for n in dif if "bulk" in n.lower()][0]
hdr = [n for n in dif if "header" in n.lower()][0]
put("ablNoise", f"{max(abs(x) for x in dif[ctrl]):.4f}")
put("ablHdrStd", f"{abs(dif[hdr][0]):.4f}"); put("ablHdrBlock", f"{abs(dif[hdr][1]):.4f}")
put("nAblGroups", str(len(dif) - 0))
others = [n for n in dif if n not in (ctrl, hdr)]
put("ablOtherMaxStd", f"{max(abs(dif[n][0]) for n in others):.4f}")
put("ablOtherMaxBlock", f"{max(abs(dif[n][1]) for n in others):.4f}")

# ------------------------------------------------------------------ unseen-day probe
mu = J(R / "matched_fpr_unseen.json")["models"]
up = J(R / "unseen_benign_probe.json")
put("nUnseenRows", thou(up["n_probe_rows"])); put("nUnseenChunks", thou(up["n_probe_groups"]))
put("nUnseenFeat", str(up["n_features"]))
urows = []
for k, name in [("xgb", "XGBoost \\#4"), ("lgbm", "LightGBM"), ("rf", "Random Forest \\#7"), ("dl", "MLP"), ("lr", "Log. regression")]:
    e = mu[k]
    urows.append(f"{name} & {p2(e['0.001']['unseen_day_fpr'])} & {p2(e['0.005']['unseen_day_fpr'])} "
                 f"[{p2(e['0.005']['ci95'][0])}, {p2(e['0.005']['ci95'][1])}] & {p2(e['0.01']['unseen_day_fpr'])} \\\\")
write_rows(OUT / "tab_unseen.tex", urows)
vals05 = [mu[k]["0.005"]["unseen_day_fpr"] for k in mu]
put("unseenHalfLo", p2(min(vals05))); put("unseenHalfHi", p2(max(vals05)))
put("unseenXgbDefault", p2(up["models"]["xgb"]["fpr_unseen_benign"]["point"]))
put("unseenXgbControl", p2(up["models"]["xgb"]["fpr_control_test_fold_benign"]["point"]))
put("unseenTenthXgb", p2(mu["xgb"]["0.001"]["unseen_day_fpr"]))
oth = [mu[k]["0.001"]["unseen_day_fpr"] for k in ("lgbm", "rf", "dl", "lr")]
put("unseenTenthOthersLo", p2(min(oth))); put("unseenTenthOthersHi", p2(max(oth)))

# ------------------------------------------------------------------ TreeSHAP
ts_ = J(R / "treeshap_global.json")
put("nShapRows", thou(ts_["n_rows"]))
put("nShapPort", str(ts_["per_class"]["portscan"]["rows"]))
put("nShapBrute", str(ts_["per_class"]["bruteforce"]["rows"]))
for cls, nm in [("dos", "Dos"), ("ddos", "Ddos")]:
    t = ts_["per_class"][cls]["top10"]
    put(f"shap{nm}One", "\\texttt{" + tex_us(t[0]["feature"]) + "}")
    put(f"shap{nm}Two", "\\texttt{" + tex_us(t[1]["feature"]) + "}")
put("nShapZero", str(len(ts_["zero_importance_features"])))

# ------------------------------------------------------------------ gas benchmark
gas = J(D / "gas_benchmark.json")
grows = []
for r in gas:
    lab = "Per-record" if r["batch_size"] == 1 else f"Merkle, batch {r['batch_size']}"
    red = "--" if r["batch_size"] == 1 else p1(r["reduction_pct"] / 100)
    grows.append(f"{lab} & {r['tx_count']} & {thou(r['gas_per_record'])} & {red} \\\\")
write_rows(OUT / "tab_gas.tex", grows)
put("nGasRecords", thou(gas[0]["tx_count"]))
put("gasPerRecord", thou(gas[0]["gas_per_record"]))
put("gasBatchTen", thou(gas[1]["gas_per_record"])); put("gasBatchFiveHundred", thou(gas[-1]["gas_per_record"]))

# ------------------------------------------------------------------ write macros
lines = ["% AUTO-GENERATED by paper/make_assets.py -- do not edit"]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(N.items())]
(OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
print(f"wrote {len(N)} macros, 4 tables, 1 figure")
