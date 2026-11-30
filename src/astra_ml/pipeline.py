"""Cache-aware, resumable stages of the honest-evaluation study.

All long computations append results to disk after every unit of work, so an interrupted run
resumes where it stopped. Heavy intermediate arrays live in ``ASTRA_WORK_DIR`` (not committed);
metrics and figures are written to ``results/``.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np

from . import data, experiments as E, metrics as M, models as MD, splits as S

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("ASTRA_WORK_DIR", "/home/claude/work/cache"))
RES = REPO / "results"
DL_PY = os.environ.get("ASTRA_DL_PYTHON", "/home/claude/venv_dl/bin/python")
DL_SCRIPT = REPO / "src" / "astra_ml" / "dl_jax.py"

CHUNK, SEED = 500, 42                 # chunk size (rows) for grouping; split seed
CAP_TUNE, CAP_FINAL, CAP_HARD = 60_000, 300_000, 60_000   # per-class training caps
N_TRIALS = 8                          # identical random-search budget for every family
FAMILIES = ["lr", "rf", "xgb", "lgbm", "dl"]
# One hand-chosen 1D-CNN (convolution over the 51 feature positions). It was NOT part of the 8-trial tuning:
# no hyper-parameter search was run for it, and it did not take part in the selection rule.
CNN_CFG = {"arch": "cnn", "channels": 16, "n_layers": 2, "kernel": 3, "width": 128, "dropout": 0.1, "lr": 0.002,
           "weight_decay": 1e-4, "batch_size": 1024, "epochs": 10, "class_weight": "sqrt"}
LOSO = [1, 2, 4, 5, 6, 7]             # FTP, SSH, Hulk, GoldenEye, slowloris, Slowhttptest
CLS = data.CLASSES
SUBN = data.SUBTYPE_NAMES


def jl_read(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def context() -> SimpleNamespace:
    ds = data.load_dataset(WORK / "dataset.npz")
    c = SimpleNamespace(**{k: ds[k] for k in ["X", "y", "sub", "raw_idx", "Xo", "subo", "raw_idx_o", "overlap_o"]})
    c.chunk = S.assign_chunks(len(c.y), CHUNK)
    f = WORK / "split.npz"
    if f.exists():
        c.sp = dict(np.load(f))
    else:
        c.sp = S.outer_inner(c.y, c.chunk, SEED)
        np.savez(f, **c.sp)
    return c


def split_summary(c) -> dict:
    out = {"chunk_size": CHUNK, "seed": SEED, "n_chunks_total": int(len(np.unique(c.chunk)))}
    for name in ["tr", "val", "dev", "test"]:
        idx = c.sp[name]
        out[name] = {"rows": int(len(idx)), "chunks": int(len(np.unique(c.chunk[idx]))),
                     "per_class": S.group_counts(c.y[idx], c.chunk[idx], CLS)}
    (RES / "split_summary.json").write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------ tuning
def stage_tune(c, families=("lr", "rf", "xgb", "lgbm"), n_trials=N_TRIALS, log=print):
    for fam in families:
        E.tune_family(fam, c.X, c.y, c.sp["tr"], c.sp["val"], n_trials, CAP_TUNE, 0, RES / "tuning_trials.jsonl", log=log)


def stage_tune_dl(c, n_trials=N_TRIALS):
    sub = S.capped_subsample(c.y, c.sp["tr"], CAP_TUNE, 0)           # identical subsample as the other families
    f = WORK / "tune_dl.npz"
    if not f.exists():
        np.savez(f, Xtr=c.X[sub], ytr=c.y[sub], Xva=c.X[c.sp["val"]], yva=c.y[c.sp["val"]])
    subprocess.run([DL_PY, str(DL_SCRIPT), "tune", "--data", str(f), "--trials", str(n_trials), "--seed", "0",
                    "--out", str(WORK / "tune_dl.json")], check=True)
    src = WORK / "tune_dl.json.jsonl"
    (RES / "tuning_trials_dl.jsonl").write_text(src.read_text())


def summarize_tuning() -> dict:
    rows = jl_read(RES / "tuning_trials.jsonl") + jl_read(RES / "tuning_trials_dl.jsonl")
    summ = {}
    for fam in FAMILIES:
        r_all = [x for x in rows if x["family"] == fam]
        if not r_all:
            continue
        r = [x for x in r_all if not x.get("aborted")]
        best = max(r, key=lambda x: x["val_macro_f1"])
        v = np.array([x["val_macro_f1"] for x in r])
        summ[fam] = {"trials": len(r_all), "trials_completed": len(r), "trials_aborted_time_cap": len(r_all) - len(r),
                     "train_rows_per_trial": r[0]["n_train"], "val_rows": r[0]["n_val"],
                     "compute_seconds_total": round(sum(x["fit_seconds"] for x in r_all), 1),
                     "val_macro_f1_best": best["val_macro_f1"], "val_macro_f1_median": float(np.median(v)),
                     "val_macro_f1_worst": float(v.min()), "best_trial": best["trial"], "best_config": best["config"]}
    sel = {"best_overall": max(summ, key=lambda f: summ[f]["val_macro_f1_best"]),
           "best_treeshap_compatible": "xgb" if "xgb" in summ else None,
           "configs": {f: summ[f]["best_config"] for f in summ},
           "criterion": "validation macro-F1 on inner-validation chunks (test fold untouched)"}
    (RES / "tuning_summary.json").write_text(json.dumps(summ, indent=1))
    (RES / "selection.json").write_text(json.dumps(sel, indent=1))
    return {"summary": summ, "selection": sel}


# ------------------------------------------------------------------ fitting helpers
def fit_predict(fam, cfg, Xtr, ytr, evals: dict, seed=0):
    """Fit one model and return ({name: proba}, seconds, model or None). DL runs in its own env."""
    if fam == "dl":
        with tempfile.TemporaryDirectory(dir=WORK) as td:
            td = Path(td)
            np.savez(td / "d.npz", Xtr=Xtr, ytr=ytr, **{f"eval_{k}": v for k, v in evals.items()})
            (td / "cfg.json").write_text(json.dumps(cfg))
            subprocess.run([DL_PY, str(DL_SCRIPT), "fit", "--data", str(td / "d.npz"), "--config", str(td / "cfg.json"),
                            "--out", str(td / "m.npz"), "--seed", str(seed)], check=True, stdout=subprocess.DEVNULL)
            z = np.load(td / "m.npz")
            probs = {k: z[f"proba_{k}"].astype(np.float32) for k in evals}
            secs = float(z["fit_seconds"])
            if os.environ.get("ASTRA_KEEP_DL"):
                import shutil; shutil.copy(td / "m.npz", WORK / "dl_model.npz")
        return probs, secs, None
    m, secs = MD.fit(fam, cfg, Xtr, ytr, seed)
    return {k: m.predict_proba(v).astype(np.float32) for k, v in evals.items()}, secs, m


def scaled_features(c):
    """RobustScaler (as in the deployed API) fit on the dev rows only; features cached as float32."""
    from sklearn.preprocessing import RobustScaler
    f, fo, fs = WORK / "Xs.npy", WORK / "Xos.npy", WORK / "scaler.pkl"
    if f.exists() and fs.exists():
        return np.load(f, mmap_mode="r"), np.load(fo), joblib.load(fs)
    sc = RobustScaler().fit(c.X[c.sp["dev"]])
    Xs = np.empty(c.X.shape, dtype=np.float32)
    for i in range(0, len(c.X), 200_000):
        Xs[i:i + 200_000] = sc.transform(c.X[i:i + 200_000])
    np.save(f, Xs); np.save(fo, sc.transform(c.Xo).astype(np.float32)); joblib.dump(sc, fs)
    return np.load(f, mmap_mode="r"), np.load(fo), sc


def final_specs(sel, c):
    cfgs = sel["configs"]
    rf_cfg = {**cfgs["rf"], "max_samples": int(min(CAP_TUNE * 3.1, 187_000))}
    return {
        "lr": ("lr", cfgs["lr"]), "rf": ("rf", rf_cfg), "xgb": ("xgb", cfgs["xgb"]),
        "lgbm": ("lgbm", cfgs["lgbm"]), "dl": ("dl", cfgs["dl"]),
        "rf_shipped_cfg": ("rf", {**MD.SHIPPED_RF, "max_samples": 187_000}),
        "xgb_shipped_cfg": ("xgb", MD.SHIPPED_XGB),
        "dl_cnn": ("dl", CNN_CFG),
    }


def stage_final(c, sel, names=None, log=print):
    """Fit every selected configuration on the same final training set and save test/OOS probabilities."""
    Xs, Xos, sc = scaled_features(c)
    ftr = S.capped_subsample(c.y, c.sp["dev"], CAP_FINAL, 1)
    te = c.sp["test"]
    for name, (fam, cfg) in final_specs(sel, c).items():
        if names and name not in names:
            continue
        out = WORK / f"final_{name}.npz"
        if out.exists():
            continue
        scaled = fam in ("rf", "xgb", "lgbm")      # trees see API-style scaled features; LR/DL do their own transform
        Xtr = Xs[ftr] if scaled else c.X[ftr]
        ev = {"test": (Xs[te] if scaled else c.X[te]), "oos": (Xos if scaled else c.Xo)}
        probs, secs, m = fit_predict(fam, cfg, np.ascontiguousarray(Xtr), c.y[ftr], ev, seed=0)
        np.savez_compressed(out, proba_test=probs["test"], proba_oos=probs["oos"], fit_seconds=secs,
                            n_train=len(ftr), cfg=json.dumps(cfg), family=fam, scaled=scaled)
        if name in ("xgb", "rf", "lgbm", "xgb_shipped_cfg") and m is not None:
            joblib.dump(m, WORK / f"model_{name}.pkl", compress=3)
        log(f"final {name}: fit {secs:.0f}s on {len(ftr)} rows")
    return ftr


def _ci(x):
    return {"point": x[0], "lo": x[1], "hi": x[2]} if isinstance(x, tuple) else x


def report_final(c, sel) -> dict:
    """Test-fold metrics for every final model with group-bootstrap CIs (groups = 500-row chunks)."""
    from sklearn.metrics import average_precision_score
    te = c.sp["test"]; yt, g = c.y[te], c.chunk[te]
    preds, probs = {}, {}
    for name in final_specs(sel, c):
        f = WORK / f"final_{name}.npz"
        if f.exists():
            z = np.load(f); probs[name] = z["proba_test"]; preds[name] = probs[name].argmax(1)
    if "rf" in preds and "xgb" in preds:
        preds["fusion_tuned_rf_xgb"] = M.fuse_rf_xgb(preds["rf"], preds["xgb"])
    if "rf_shipped_cfg" in preds and "xgb_shipped_cfg" in preds:
        preds["fusion_shipped_cfg"] = M.fuse_rf_xgb(preds["rf_shipped_cfg"], preds["xgb_shipped_cfg"])
    out = {"n_test": int(len(te)), "n_test_chunks": int(len(np.unique(g))),
           "test_rows_per_class": {CLS[i]: int((yt == i).sum()) for i in range(5)},
           "test_chunks_per_class": {CLS[i]: int(len(np.unique(g[yt == i]))) for i in range(5)}, "models": {}}
    for name, p in preds.items():
        cm_g, _ = M.cm_by_group(yt, p, g)
        point = M.metrics_from_cm(cm_g.sum(0)); ci = M.group_bootstrap(cm_g, 2000, seed=0)
        rec = {"metrics": point, "ci95": ci, "confusion": cm_g.sum(0).astype(int).tolist()}
        if name in probs:
            rec["pr_auc"] = {CLS[i]: float(average_precision_score(yt == i, probs[name][:, i])) for i in range(5)}
        z = np.load(WORK / f"final_{name}.npz") if (WORK / f"final_{name}.npz").exists() else None
        if z is not None:
            rec["fit_seconds"] = float(z["fit_seconds"]); rec["n_train"] = int(z["n_train"]); rec["config"] = json.loads(str(z["cfg"]))
        out["models"][name] = rec
    (RES / "final_test_metrics.json").write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------ hard protocols
def hard_protocol_defs(c):
    sub, sp, y = c.sub, c.sp, c.y
    allidx = np.arange(len(y))
    protos = [("standard_chunk_holdout", sp["dev"], sp["test"], None)]
    for s in LOSO:
        held = sp["dev"][sub[sp["dev"]] == s]
        protos.append((f"loso:{SUBN[s]}", sp["dev"][sub[sp["dev"]] != s], np.union1d(sp["test"], held), s))
    last_c = np.concatenate([np.flatnonzero(y == k)[int(0.8 * (y == k).sum()):] for k in range(5)])
    protos.append(("block_classwise_last20", np.setdiff1d(allidx, last_c), np.sort(last_c), None))
    last_s = np.concatenate([np.flatnonzero(sub == s)[int(0.8 * (sub == s).sum()):] for s in range(data.N_IN_SCOPE_SUBTYPES)])
    protos.append(("block_subtype_last20", np.setdiff1d(allidx, last_s), np.sort(last_s), None))
    return protos


def run_hard(c, tag, fam, cfg, jsonl=None, log=print):
    jsonl = jsonl or RES / "hard_protocols.jsonl"
    done = {(r["model"], r["protocol"]) for r in jl_read(jsonl)}
    fh = open(jsonl, "a")
    for pname, tr, te, held in hard_protocol_defs(c):
        sfile = WORK / ("hs_" + tag.replace(":", "_") + "__" + pname.replace(":", "_").replace(" ", "_") + ".npz")
        row_done = (tag, pname) in done
        if row_done and sfile.exists():
            continue
        trc = S.capped_subsample(c.y, tr, CAP_HARD, 0)
        probs, secs, _ = fit_predict(fam, cfg, c.X[trc], c.y[trc], {"te": c.X[te]}, seed=0)
        p = probs["te"].argmax(1)
        yt, g, st = c.y[te], c.chunk[te], c.sub[te]
        cm_g, _ = M.cm_by_group(yt, p, g)
        row = {"model": tag, "family": fam, "protocol": pname, "n_train_fit": int(len(trc)), "n_test": int(len(te)),
               "test_unique_flows_per_class": {CLS[i]: int((yt == i).sum()) for i in range(5)},
               "test_unique_flows_per_subtype": {SUBN[s]: int((st == s).sum()) for s in np.unique(st)},
               "train_rows_per_subtype": {SUBN[s]: int((c.sub[tr] == s).sum()) for s in range(data.N_IN_SCOPE_SUBTYPES)},
               "n_test_chunks": int(cm_g.shape[0]), "metrics": M.metrics_from_cm(cm_g.sum(0)),
               "ci95": M.group_bootstrap(cm_g, 1000, seed=0), "fit_seconds": round(secs, 1)}
        by_sub = {}
        for s in np.unique(st):
            m = st == s; k = int(data.SUBTYPE_TO_CLASS_ID[s])
            r_all = M.group_bootstrap_rate(p[m] == k, g[m], 1000, 0)
            r_any = M.group_bootstrap_rate(p[m] != 0, g[m], 1000, 0) if k != 0 else None
            by_sub[SUBN[s]] = {"n": int(m.sum()), "n_chunks": r_all[3],
                               "recall_as_own_class": {"point": r_all[0], "lo": r_all[1], "hi": r_all[2]},
                               "flagged_as_any_threat": ({"point": r_any[0], "lo": r_any[1], "hi": r_any[2]} if r_any else None),
                               "predicted_class_counts": {CLS[j]: int((p[m] == j).sum()) for j in range(5)}}
        row["by_subtype"] = by_sub
        if held is not None:
            row["held_out_subtype"] = SUBN[held]
        np.savez_compressed(sfile, score=(1.0 - probs["te"][:, 0]).astype(np.float32), pred=p.astype(np.int8),
                            y=yt.astype(np.int8), sub=st.astype(np.int8), g=g.astype(np.int32))
        if not row_done:
            fh.write(json.dumps(row) + "\n"); fh.flush()
        log(f"{tag} {pname}: macro-F1 {row['metrics']['macro_f1']:.4f} ({secs:.0f}s)")


# ------------------------------------------------------------------ probes
def oos_report(c, sel) -> dict:
    """How each final model treats attack types it was never trained on (Bot, Web Attack x3, Heartbleed)."""
    g = (c.raw_idx_o // CHUNK).astype(np.int64)
    preds = {}
    for name in final_specs(sel, c):
        f = WORK / f"final_{name}.npz"
        if f.exists():
            preds[name] = np.load(f)["proba_oos"].argmax(1)
    if "rf" in preds and "xgb" in preds:
        preds["fusion_tuned_rf_xgb"] = M.fuse_rf_xgb(preds["rf"], preds["xgb"])
    if "rf_shipped_cfg" in preds and "xgb_shipped_cfg" in preds:
        preds["fusion_shipped_cfg"] = M.fuse_rf_xgb(preds["rf_shipped_cfg"], preds["xgb_shipped_cfg"])
    out = {"note": "flagged = predicted as any threat class (not benign); no OOS class exists in the label set",
           "rows_identical_to_in_scope_vector": int(c.overlap_o.sum()), "models": {}}
    for name, p in preds.items():
        rec = {}
        for s in range(data.N_IN_SCOPE_SUBTYPES, len(SUBN)):
            m = c.subo == s
            if not m.any():
                continue
            r = M.group_bootstrap_rate(p[m] != 0, g[m], 1000, 0)
            rec[SUBN[s]] = {"n": int(m.sum()), "n_groups": r[3], "flagged": {"point": r[0], "lo": r[1], "hi": r[2]},
                            "predicted_class_counts": {CLS[j]: int((p[m] == j).sum()) for j in range(5)}}
        out["models"][name] = rec
    (RES / "out_of_scope_probe.json").write_text(json.dumps(out, indent=1))
    return out


def build_unseen_benign(c, cleaned_csv, raw_csv=None):
    """Benign rows present in cicids2017_cleaned.csv but absent from mydata.csv, on the 39 shared deployed features."""
    from . import audit
    f = WORK / "unseen_benign_39.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return z["X"], z["groups"], list(z["cols"])
    Xc, names, lab = audit.read_cleaned(cleaned_csv)
    mask = np.load(WORK / "extra_mask.npy")
    cols = [n for n in data.FEATURES if n in names]
    ci = [names.index(n) for n in cols]
    fi = [data.FEATURES.index(n) for n in cols]
    Xe = Xc[mask][:, ci]
    pos = np.flatnonzero(mask)
    h_e = data.row_hash(Xe)
    keep = ~np.isin(h_e, data.row_hash(c.X[:, fi]))                 # drop exact twins of our rows
    first = ~__import__("pandas").Series(h_e).duplicated().to_numpy()
    keep &= first
    X, groups = Xe[keep], (pos[keep] // CHUNK).astype(np.int64)
    np.savez(f, X=X, groups=groups, cols=np.array(cols), n_before=int(mask.sum()))
    return X, groups, cols


def unseen_benign_probe(c, sel, cleaned_csv, tags=None, log=print) -> dict:
    """False-positive rate on benign traffic that is absent from the training file (a different capture period),
    using models restricted to the 39 features both files share. Control: same model, benign rows of the test fold."""
    Xp, gp, cols = build_unseen_benign(c, cleaned_csv)
    fi = [data.FEATURES.index(n) for n in cols]
    ftr = S.capped_subsample(c.y, c.sp["dev"], CAP_FINAL, 1)
    te = c.sp["test"]; yt, gt = c.y[te], c.chunk[te]
    names = [n for n in ("xgb", "xgb_shipped_cfg", "lgbm", "rf", "rf_shipped_cfg", "lr", "dl", "dl_cnn")]
    tags = tags or [(n, n) for n in names]
    out = {"n_probe_rows": int(len(Xp)), "n_probe_groups": int(len(np.unique(gp))), "features_used": cols,
           "n_features": len(cols), "models": {}}
    seen = set()
    for tag, fam in tags:
        if fam in seen:
            continue
        seen.add(fam)
        fam_name, cfg = final_specs(sel, c)[fam]
        probs, secs, _ = fit_predict(fam_name, cfg, c.X[ftr][:, fi], c.y[ftr],
                                     {"test": c.X[te][:, fi], "probe": Xp}, seed=0)
        np.savez_compressed(WORK / f"unseen_scores_{fam}.npz", s_test=(1 - probs["test"][:, 0]).astype(np.float32), y_test=yt.astype(np.int8),
                            g_test=gt.astype(np.int32), s_probe=(1 - probs["probe"][:, 0]).astype(np.float32), g_probe=gp.astype(np.int32))
        pt, pp = probs["test"].argmax(1), probs["probe"].argmax(1)
        cm_g, _ = M.cm_by_group(yt, pt, gt)
        fpr_t = M.group_bootstrap_rate(pt[yt == 0] != 0, gt[yt == 0], 1000, 0)
        fpr_p = M.group_bootstrap_rate(pp != 0, gp, 1000, 0)
        out["models"][tag] = {
            "family": fam_name, "fit_seconds": round(secs, 1),
            "test_fold_macro_f1_39_features": M.metrics_from_cm(cm_g.sum(0))["macro_f1"],
            "test_fold_macro_f1_39_ci95": M.group_bootstrap(cm_g, 1000, 0)["macro_f1"],
            "fpr_control_test_fold_benign": {"point": fpr_t[0], "lo": fpr_t[1], "hi": fpr_t[2], "n": int((yt == 0).sum()), "groups": fpr_t[3]},
            "fpr_unseen_benign": {"point": fpr_p[0], "lo": fpr_p[1], "hi": fpr_p[2], "n": int(len(pp)), "groups": fpr_p[3]},
            "unseen_benign_pred_counts": {CLS[j]: int((pp == j).sum()) for j in range(5)}}
        log(f"unseen-benign {tag}: FPR {fpr_p[0]:.5f} vs control {fpr_t[0]:.5f}")
    (RES / "unseen_benign_probe.json").write_text(json.dumps(out, indent=1))
    return out


FEATURE_GROUPS = {
    "inter-arrival times (IAT)": lambda n: "IAT" in n,
    "active/idle times": lambda n: n.startswith("Active_") or n.startswith("Idle_"),
    "packet-length statistics": lambda n: "Packet_Length" in n,
    "TCP flag features": lambda n: "Flag" in n,
    "headers / TCP window / segment": lambda n: n in ("Fwd_Header_Length", "Bwd_Header_Length", "Init_Win_bytes_forward",
                                                      "Init_Win_bytes_backward", "min_seg_size_forward", "act_data_pkt_fwd"),
    "duration, volume and rates": lambda n: n in ("Flow_Duration", "Total_Fwd_Packets", "Total_Length_of_Fwd_Packets",
                                                   "Flow_Bytes/s", "Flow_Packets/s", "Bwd_Packets/s", "Down/Up_Ratio"),
    "bulk features (constant here)": lambda n: "Bulk" in n,
}


def ablation(c, sel, log=print) -> dict:
    """Retrain the tuned XGBoost without one feature group at a time (tuning-size training set)."""
    cfg = sel["configs"]["xgb"]
    fh = RES / "ablation.jsonl"
    done = {(r["removed"], r["protocol"]) for r in jl_read(fh)}
    protos = {n: (tr, te) for n, tr, te, _ in hard_protocol_defs(c) if n in ("standard_chunk_holdout", "block_subtype_last20")}
    out = open(fh, "a")
    for removed in [None] + list(FEATURE_GROUPS):
        keep = [i for i, n in enumerate(data.FEATURES) if removed is None or not FEATURE_GROUPS[removed](n)]
        for pname, (tr, te) in protos.items():
            if (removed or "none", pname) in done:
                continue
            trc = S.capped_subsample(c.y, tr, CAP_HARD, 0)
            m, secs = MD.fit("xgb", cfg, c.X[trc][:, keep], c.y[trc], 0)
            p = m.predict(c.X[te][:, keep])
            cm_g, _ = M.cm_by_group(c.y[te], p, c.chunk[te])
            row = {"removed": removed or "none", "n_removed": 51 - len(keep), "protocol": pname,
                   "metrics": M.metrics_from_cm(cm_g.sum(0)), "ci95": M.group_bootstrap(cm_g, 500, 0), "fit_seconds": round(secs, 1)}
            out.write(json.dumps(row) + "\n"); out.flush()
            log(f"ablation -{removed} {pname}: macro-F1 {row['metrics']['macro_f1']:.4f}")
    return {"done": True}


def shap_global(c, n=20_000) -> dict:
    """Mean |TreeSHAP| per class (exact, XGBoost pred_contribs) on a random sample of test-fold flows."""
    import xgboost as xgb
    Xs, _, _ = scaled_features(c)
    m = joblib.load(WORK / "model_xgb.pkl")
    te = c.sp["test"]
    idx = np.sort(np.random.default_rng(0).choice(te, min(n, len(te)), replace=False))
    contrib = m.get_booster().predict(xgb.DMatrix(np.asarray(Xs[idx])), pred_contribs=True, validate_features=False)
    y = c.y[idx]
    out = {"n_rows": int(len(idx)), "method": "xgboost pred_contribs (exact TreeSHAP), mean |phi| over rows of the true class", "per_class": {}}
    for k in range(5):
        phi = np.abs(contrib[y == k, k, :-1]).mean(0)
        order = np.argsort(-phi)[:10]
        out["per_class"][CLS[k]] = {"rows": int((y == k).sum()), "top10": [{"feature": data.FEATURES[i], "mean_abs_shap": float(phi[i])} for i in order]}
    allphi = np.mean([np.abs(contrib[y == k, k, :-1]).mean(0) for k in range(5)], axis=0)
    out["zero_importance_features"] = [data.FEATURES[i] for i in np.flatnonzero(allphi == 0)]
    (RES / "treeshap_global.json").write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------ selection with a hard criterion
SEL_LOSO = [1, 6, 7]   # FTP-Patator, slowloris, Slowhttptest (selection folds; see docs/selection_rule.md)


def candidates(top_k=3):
    rows = jl_read(RES / "tuning_trials.jsonl") + jl_read(RES / "tuning_trials_dl.jsonl")
    out = []
    for fam in FAMILIES:
        r = sorted([x for x in rows if x["family"] == fam and not x.get("aborted")], key=lambda x: -x["val_macro_f1"])[:top_k]
        out += r
    return out


def stage_hard_selection(c, top_k=3, log=print):
    fh_path = RES / "selection_hard_folds.jsonl"
    done = {(r["family"], r["trial"], r["held"]) for r in jl_read(fh_path)}
    fh = open(fh_path, "a")
    sp = c.sp
    for cand in candidates(top_k):
        for s in SEL_LOSO:
            key = (cand["family"], cand["trial"], SUBN[s])
            if key in done:
                continue
            tr = sp["tr"][c.sub[sp["tr"]] != s]
            held_tr = sp["tr"][c.sub[sp["tr"]] == s]
            te = np.union1d(sp["val"], held_tr)
            trc = S.capped_subsample(c.y, tr, CAP_TUNE, 0)
            probs, secs, _ = fit_predict(cand["family"], cand["config"], c.X[trc], c.y[trc], {"te": c.X[te]}, seed=0)
            p = probs["te"].argmax(1)
            mt = M.metrics_from_cm(M.confusion(c.y[te], p))
            held = c.sub[te] == s
            k = int(data.SUBTYPE_TO_CLASS_ID[s])
            row = {"family": cand["family"], "trial": cand["trial"], "held": SUBN[s], "macro_f1": mt["macro_f1"],
                   "held_n": int(held.sum()), "held_flagged_any_threat": float((p[held] != 0).mean()),
                   "held_recall_own_class": float((p[held] == k).mean()), "fit_seconds": round(secs, 1)}
            fh.write(json.dumps(row) + "\n"); fh.flush()
            log(f"hardsel {cand['family']}#{cand['trial']} -{SUBN[s]}: macro-F1 {mt['macro_f1']:.4f}")


def select_final() -> dict:
    """Apply docs/selection_rule.md and write results/selection.json (both rankings are stored)."""
    cands = candidates()
    hard = jl_read(RES / "selection_hard_folds.jsonl")
    tab = []
    for cd in cands:
        folds = [h for h in hard if h["family"] == cd["family"] and h["trial"] == cd["trial"]]
        if len(folds) < len(SEL_LOSO):
            continue
        tab.append({"family": cd["family"], "trial": cd["trial"], "config": cd["config"],
                    "val_macro_f1": cd["val_macro_f1"], "hard_score": float(np.mean([h["macro_f1"] for h in folds])),
                    "hard_folds": {h["held"]: h["macro_f1"] for h in folds},
                    # report-only (never used for selection): detection of the held-out variant itself
                    "held_flagged_any_threat": {h["held"]: h["held_flagged_any_threat"] for h in folds},
                    "held_recall_own_class": {h["held"]: h["held_recall_own_class"] for h in folds},
                    "held_n": {h["held"]: h["held_n"] for h in folds}})
    def best(rows):
        top = max(r["hard_score"] for r in rows)
        near = [r for r in rows if top - r["hard_score"] < 0.002]
        return max(near, key=lambda r: r["val_macro_f1"])
    chosen = {}
    for fam in FAMILIES:
        rows = [r for r in tab if r["family"] == fam]
        if rows:
            chosen[fam] = best(rows)
    overall = best(list(chosen.values()))
    by_val = max(chosen.values(), key=lambda r: r["val_macro_f1"])
    sel = {"rule": "docs/selection_rule.md", "candidates": tab, "chosen_per_family": {f: {k: v for k, v in r.items() if k != "config"} | {"config": r["config"]} for f, r in chosen.items()},
           "configs": {f: r["config"] for f, r in chosen.items()},
           "best_overall": overall["family"], "best_overall_by_hard_score": overall["family"],
           "best_overall_by_in_distribution_val": by_val["family"],
           "rankings_disagree": overall["family"] != by_val["family"] or any(
               max([r for r in tab if r["family"] == f], key=lambda r: r["val_macro_f1"])["trial"] != chosen[f]["trial"] for f in chosen),
           "best_treeshap_compatible": "xgb" if "xgb" in chosen else None}
    (RES / "selection.json").write_text(json.dumps(sel, indent=1))
    return sel


# ------------------------------------------------------------------ diagnostics: held-out variant detection
def ssh_golden_diagnostics(c, sel, seeds=(0, 1, 2), log=print):
    """Leave-one-subtype-out detection of GoldenEye (and SSH-Patator for DL) with one factor changed at a time.
    Factors named by the independent pipeline: 50k cap, first-80% window of the remaining rows, keeping label-conflict
    vectors, 8 NN epochs. Added by me: class weighting off. Test rows = all flows of the held-out subtype."""
    f2 = WORK / "dataset_keepconf.npz"
    if not f2.exists():
        data.prepare(os.environ.get("ASTRA_RAW_CSV", "/home/claude/data/mydata.csv"), f2, drop_conflicts=False)
    d2 = data.load_dataset(f2)
    cfg_dl, cfg_x = dict(sel["configs"]["dl"]), dict(sel["configs"]["xgb"])
    out_path = RES / "ssh_golden_diagnostics.jsonl"
    done = {(r["family"], r["held"], r["variant"], r["seed"]) for r in jl_read(out_path)}
    fh = open(out_path, "a")

    def variant_defs(fam, cfg):
        base = dict(cap=60_000, window=False, keepconf=False, cfg=cfg)
        v = {"B0_all_rows_except_held": base,
             "V1_cap50k": {**base, "cap": 50_000},
             "V2_first80pct_window": {**base, "window": True},
             "V3_keep_conflict_vectors": {**base, "keepconf": True}}
        if fam == "dl":
            v["V4_8_epochs"] = {**base, "cfg": {**cfg, "epochs": 8}}
            v["V5_no_class_weights"] = {**base, "cfg": {**cfg, "class_weight": "none"}}
        v["V6_all_independent_factors"] = {**base, "cap": 50_000, "window": True, "keepconf": True,
                                           "cfg": {**cfg, "epochs": 8, "class_weight": "none"} if fam == "dl" else cfg}
        return v

    jobs = [("dl", cfg_dl, 5), ("xgb", cfg_x, 5), ("dl", cfg_dl, 2)]
    for fam, cfg, s in jobs:
        held_idx = np.flatnonzero(c.sub == s)
        g = c.chunk[held_idx]; k = int(data.SUBTYPE_TO_CLASS_ID[s])
        vd = variant_defs(fam, cfg)
        if s == 2 or fam == "xgb":      # SSH and the tree reference only for the baseline and the all-factors variant
            vd = {n: v for n, v in vd.items() if n.startswith(("B0", "V6", "V2"))}
        for vname, v in vd.items():
            for seed in seeds:
                if (fam, SUBN[s], vname, seed) in done:
                    continue
                X, y, sub = (d2["X"], d2["y"], d2["sub"]) if v["keepconf"] else (c.X, c.y, c.sub)
                rem = np.flatnonzero(sub != s)
                if v["window"]:
                    rem = rem[: int(0.8 * len(rem))]
                tr = S.capped_subsample(y, rem, v["cap"], seed)
                probs, secs, _ = fit_predict(fam, v["cfg"], X[tr], y[tr], {"held": c.X[held_idx]}, seed=seed)
                p = probs["held"].argmax(1)
                r_any = M.group_bootstrap_rate(p != 0, g, 500, 0)
                row = {"family": fam, "held": SUBN[s], "variant": vname, "seed": seed, "n_train": int(len(tr)),
                       "train_class_counts": np.bincount(y[tr], minlength=5).tolist(), "n_held": int(len(held_idx)),
                       "flagged_any_threat": r_any[0], "flagged_ci": [r_any[1], r_any[2]],
                       "recall_own_class": float((p == k).mean()), "fit_seconds": round(secs, 1)}
                fh.write(json.dumps(row) + "\n"); fh.flush()
                log(f"{fam} {SUBN[s]} {vname} seed{seed}: flagged {r_any[0]:.3f}")


# ------------------------------------------------------------------ extra (untuned) candidate on the selection folds
def score_extra_candidate(c, name, fam, cfg, log=print):
    """Score a candidate that was NOT tuned and is NOT part of the selection, with the same recipe as the
    candidates in docs/selection_rule.md: in-distribution validation macro-F1 and the three selection folds."""
    fh = RES / "extra_candidates.jsonl"
    if any(r["candidate"] == name for r in jl_read(fh)):
        return
    sp = c.sp
    trc = S.capped_subsample(c.y, sp["tr"], CAP_TUNE, 0)
    probs, secs, _ = fit_predict(fam, cfg, c.X[trc], c.y[trc], {"val": c.X[sp["val"]]}, seed=0)
    val = M.metrics_from_cm(M.confusion(c.y[sp["val"]], probs["val"].argmax(1)))["macro_f1"]
    folds = {}
    for s_ in SEL_LOSO:
        tr = sp["tr"][c.sub[sp["tr"]] != s_]
        te = np.union1d(sp["val"], sp["tr"][c.sub[sp["tr"]] == s_])
        t2 = S.capped_subsample(c.y, tr, CAP_TUNE, 0)
        pr, _, _ = fit_predict(fam, cfg, c.X[t2], c.y[t2], {"te": c.X[te]}, seed=0)
        p = pr["te"].argmax(1); held = c.sub[te] == s_
        folds[SUBN[s_]] = {"macro_f1": M.metrics_from_cm(M.confusion(c.y[te], p))["macro_f1"],
                           "held_flagged_any_threat": float((p[held] != 0).mean()),
                           "held_recall_own_class": float((p[held] == int(data.SUBTYPE_TO_CLASS_ID[s_])).mean())}
    row = {"candidate": name, "family": fam, "config": cfg, "tuned": False, "val_macro_f1": val,
           "hard_score": float(np.mean([f["macro_f1"] for f in folds.values()])), "hard_folds": folds,
           "fit_seconds_first_fit": round(secs, 1), "note": "not tuned; not part of the selection"}
    open(fh, "a").write(json.dumps(row) + "\n")
    log(f"extra candidate {name}: val {val:.4f} hard {row['hard_score']:.4f}")


# ------------------------------------------------------------------ detection at a fixed benign false-alarm rate
FPR_TARGETS = (0.001, 0.005, 0.01)


def detection_at_fpr(ref_scores, tgt_scores, tgt_groups, fprs=FPR_TARGETS, n_boot=500):
    """Threshold on the attack score (1 - P(benign)) is set on held-out BENIGN flows so that they raise
    ``fpr`` false alarms; the share of target flows above it is the detection rate (chunk-bootstrap CI)."""
    out = {}
    for f in fprs:
        thr = float(np.quantile(ref_scores, 1 - f, method="higher"))
        r = M.group_bootstrap_rate(tgt_scores > thr, tgt_groups, n_boot, 0)
        out[str(f)] = {"threshold": thr, "achieved_benign_fpr": float((ref_scores > thr).mean()),
                       "rate": r[0], "ci95": [r[1], r[2]], "n": int(len(tgt_scores)), "n_groups": r[3]}
    return out


def fpr_analysis_hard() -> dict:
    out = {"fpr_targets": list(FPR_TARGETS), "threshold_rule": "attack score = 1 - P(benign); threshold set on the benign flows "
           "of the same protocol's test set (never in training) so that they produce the target false-alarm rate",
           "models": {}}
    for f in sorted(WORK.glob("hs_*.npz")):
        tag, pname = f.stem[3:].split("__", 1)
        z = np.load(f); ref = z["score"][z["y"] == 0]
        rec = {"benign_ref_n": int(len(ref)),
               "argmax_operating_point": {"benign_fpr": float((z["pred"][z["y"] == 0] != 0).mean())}, "subtypes": {}}
        for s_ in np.unique(z["sub"]):
            if s_ == 0 or s_ >= data.N_IN_SCOPE_SUBTYPES:
                continue
            m = z["sub"] == s_
            rec["subtypes"][SUBN[s_]] = {"argmax_flagged": float((z["pred"][m] != 0).mean()),
                                         "at_fixed_fpr": detection_at_fpr(ref, z["score"][m], z["g"][m])}
        out["models"].setdefault(tag, {})[pname] = rec
    (RES / "matched_fpr_hard.json").write_text(json.dumps(out, indent=1))
    return out


def fpr_analysis_oos_unseen(c, sel) -> dict:
    oos, uns = {"models": {}}, {"models": {}}
    g = (c.raw_idx_o // CHUNK).astype(np.int64)
    te = c.sp["test"]; yt = c.y[te]
    for name in final_specs(sel, c):
        f = WORK / f"final_{name}.npz"
        if not f.exists():
            continue
        z = np.load(f); ref = 1 - z["proba_test"][yt == 0, 0]; so = 1 - z["proba_oos"][:, 0]
        oos["models"][name] = {SUBN[s_]: {"n": int((c.subo == s_).sum()),
                                          "at_fixed_fpr": detection_at_fpr(ref, so[c.subo == s_], g[c.subo == s_])}
                               for s_ in range(data.N_IN_SCOPE_SUBTYPES, len(SUBN)) if (c.subo == s_).any()}
    for f in sorted(WORK.glob("unseen_scores_*.npz")):
        z = np.load(f); ref = z["s_test"][z["y_test"] == 0]; out = {}
        for fp in FPR_TARGETS:
            thr = float(np.quantile(ref, 1 - fp, method="higher"))
            r = M.group_bootstrap_rate(z["s_probe"] > thr, z["g_probe"], 500, 0)
            out[str(fp)] = {"threshold": thr, "control_fpr": float((ref > thr).mean()), "unseen_day_fpr": r[0], "ci95": [r[1], r[2]],
                            "n_probe": int(len(z["s_probe"])), "n_groups": r[3]}
        uns["models"][f.stem.replace("unseen_scores_", "")] = out
    (RES / "matched_fpr_oos.json").write_text(json.dumps(oos, indent=1))
    (RES / "matched_fpr_unseen.json").write_text(json.dumps(uns, indent=1))
    return {"oos": oos, "unseen": uns}


# ------------------------------------------------------------------ export of API-compatible artifacts
def export_models(c, sel, out_dir=None) -> dict:
    """Write an artifact folder with the same file names the API loads (scaler, rf, xgb, label encoder).
    Models are the final tuned RF and XGBoost, trained on RobustScaler-scaled features (scaler fit on the dev rows)."""
    import shutil
    import sklearn
    import xgboost
    out_dir = Path(out_dir or REPO / "models" / "astra_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    _, _, sc = scaled_features(c)
    joblib.dump(sc, out_dir / "scaler.pkl")
    joblib.dump(joblib.load(WORK / "model_xgb.pkl"), out_dir / "xgb_multiclass.pkl", compress=3)
    joblib.dump(joblib.load(WORK / "model_rf.pkl"), out_dir / "rf_multiclass.pkl", compress=3)
    shutil.copy(REPO / "artifacts" / "label_encoder.pkl", out_dir / "label_encoder.pkl")
    meta = {"libraries": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
            "features": data.FEATURES, "classes": CLS, "final_training_rows": int(len(S.capped_subsample(c.y, c.sp["dev"], CAP_FINAL, 1))),
            "xgb_config": sel["configs"]["xgb"], "rf_config": final_specs(sel, c)["rf"][1],
            "informative_features": "45 of 51 vary in the training data (6 Bulk features are constant); XGBoost #4 additionally never uses RST_Flag_Count",
            "note": "same interface as artifacts/: 51 features, 5 classes, scaler -> rf/xgb. The deep-learning models are not exported (API would need changes)."}
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=1))
    sizes = {f.name: round(f.stat().st_size / 1e6, 1) for f in out_dir.iterdir()}
    (RES / "export_sizes_mb.json").write_text(json.dumps(sizes, indent=1))
    return sizes


# ------------------------------------------------------------------ export v2: every model of the comparison
def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _fit_dl_weights(Xtr, ytr, cfg, out_npz, check_X):
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        td = Path(td)
        np.savez(td / "d.npz", Xtr=Xtr, ytr=ytr, eval_check=check_X)
        (td / "cfg.json").write_text(json.dumps(cfg))
        subprocess.run([DL_PY, str(DL_SCRIPT), "fit", "--data", str(td / "d.npz"), "--config", str(td / "cfg.json"),
                        "--out", str(out_npz), "--seed", "0"], check=True, stdout=subprocess.DEVNULL)


def export_models_v2(c, sel, out_dir=None, log=print) -> dict:
    """Write models/astra_v2/: all models of the final comparison (same training rows and seeds as stage_final)."""
    import sklearn, xgboost, lightgbm
    out = Path(out_dir or REPO / "models" / "astra_v2"); out.mkdir(parents=True, exist_ok=True)
    Xs, _, sc = scaled_features(c)
    ftr = S.capped_subsample(c.y, c.sp["dev"], CAP_FINAL, 1)
    specs = final_specs(sel, c)
    joblib.dump(sc, out / "scaler.pkl")
    from sklearn.preprocessing import LabelEncoder   # fitted on the five class names under the pinned scikit-learn
    joblib.dump(LabelEncoder().fit(CLS), out / "label_encoder.pkl")
    for src, dst in [("model_xgb_shipped_cfg.pkl", "xgb_shipped_cfg.pkl"), ("model_xgb.pkl", "xgb_tuned_4.pkl"),
                     ("model_rf.pkl", "rf_tuned_7.pkl"), ("model_lgbm.pkl", "lgbm_tuned.pkl")]:
        joblib.dump(joblib.load(WORK / src), out / dst, compress=3)
    if not (out / "rf_shipped_cfg.pkl").exists():
        fam, cfg = specs["rf_shipped_cfg"]
        m, secs = MD.fit(fam, cfg, np.ascontiguousarray(Xs[ftr]), c.y[ftr], 0)
        joblib.dump(m, out / "rf_shipped_cfg.pkl", compress=3); log(f"refit rf_shipped_cfg {secs:.0f}s")
    chk = np.ascontiguousarray(c.X[c.sp["test"][:2000]])
    for name, dst in [("dl", "dl7_weights.npz"), ("dl_cnn", "cnn_weights.npz")]:
        if not (out / dst).exists():
            _fit_dl_weights(np.ascontiguousarray(c.X[ftr]), c.y[ftr], specs[name][1], out / dst, chk); log(f"refit {name}")
    cnt = np.bincount(c.y[ftr], minlength=5).tolist()
    files = {f.name: {"mb": round(f.stat().st_size / 1e6, 2), "sha256": _sha256(f)} for f in sorted(out.iterdir()) if f.suffix in (".pkl", ".npz")}
    meta = {"libraries": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__, "numpy": np.__version__,
                          "deep learning": "trained with jax 0.12.1 (CPU) in a separate venv; weights are plain NumPy arrays"},
            "features": data.FEATURES, "classes": CLS, "final_training_rows": int(len(ftr)), "final_training_rows_per_class": dict(zip(CLS, cnt)),
            "configs": {k: v[1] for k, v in specs.items() if k in ("xgb", "rf", "lgbm", "dl", "dl_cnn", "rf_shipped_cfg", "xgb_shipped_cfg")},
            "files": files}
    (out / "metadata.json").write_text(json.dumps(meta, indent=1))
    return meta


def load_check(out_dir=None, n=5) -> dict:
    """Minimal check: every artifact loads, predicts a few rows and keeps the class order."""
    from . import dl_numpy
    out = Path(out_dir or REPO / "models" / "astra_v2")
    le = joblib.load(out / "label_encoder.pkl"); sc = joblib.load(out / "scaler.pkl")
    c = context(); te = c.sp["test"]; idx = np.array([te[np.flatnonzero(c.y[te] == k)[3]] for k in range(5)])  # one test row per class
    X = c.X[idx]; Xs = sc.transform(X); res = {"class_order": list(le.classes_), "class_order_ok": list(le.classes_) == CLS,
                                                "true_labels": [CLS[i] for i in c.y[idx]], "models": {}}
    for f in sorted(out.glob("*.pkl")):
        if f.name in ("scaler.pkl", "label_encoder.pkl"):
            continue
        m = joblib.load(f); p = m.predict_proba(Xs)
        res["models"][f.name] = {"classes_attr": [int(x) for x in m.classes_], "predicted": [CLS[i] for i in p.argmax(1)],
                                 "proba_rows_sum_to_1": bool(np.allclose(p.sum(1), 1, atol=1e-4))}
    for f in sorted(out.glob("*_weights.npz")):
        z = np.load(f); mdl = dl_numpy.load(str(f)); p = dl_numpy.predict_proba(mdl, X)
        jax_p = z["proba_check"][:0]  # placeholder (rows differ); equivalence checked on the 2000 stored rows below
        pc = dl_numpy.predict_proba(mdl, c.X[c.sp["test"][:2000]])
        res["models"][f.name] = {"arch": mdl["cfg"]["arch"], "predicted": [CLS[i] for i in p.argmax(1)],
                                 "max_abs_diff_vs_jax_on_2000_rows": float(np.abs(pc - z["proba_check"]).max())}
    (RES / "export_load_check.json").write_text(json.dumps(res, indent=1))
    return res
