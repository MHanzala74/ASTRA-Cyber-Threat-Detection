"""Loading, cleaning and labelling of CIC-IDS-2017 ``MachineLearningCVE`` flows.

The cleaning rules are deliberately explicit and every step is counted, so the
notebooks can show exactly how many rows each decision removes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# The 51 CICFlowMeter features expected by the deployed API (same names and order
# as ``EXPECTED_COLS`` in app/models.py; tests/test_astra_ml.py checks this).
FEATURES = [
    "Flow_Duration", "Total_Fwd_Packets", "Total_Length_of_Fwd_Packets",
    "Fwd_Packet_Length_Max", "Fwd_Packet_Length_Min", "Fwd_Packet_Length_Mean",
    "Bwd_Packet_Length_Max", "Bwd_Packet_Length_Min", "Flow_Bytes/s", "Flow_Packets/s",
    "Flow_IAT_Mean", "Flow_IAT_Std", "Flow_IAT_Max", "Flow_IAT_Min", "Fwd_IAT_Mean",
    "Fwd_IAT_Std", "Fwd_IAT_Min", "Bwd_IAT_Total", "Bwd_IAT_Mean", "Bwd_IAT_Std",
    "Bwd_IAT_Max", "Bwd_IAT_Min", "Fwd_PSH_Flags", "Fwd_Header_Length",
    "Bwd_Header_Length", "Bwd_Packets/s", "Min_Packet_Length", "Max_Packet_Length",
    "Packet_Length_Mean", "Packet_Length_Variance", "FIN_Flag_Count", "RST_Flag_Count",
    "PSH_Flag_Count", "ACK_Flag_Count", "URG_Flag_Count", "Down/Up_Ratio",
    "Fwd_Avg_Bytes/Bulk", "Fwd_Avg_Packets/Bulk", "Fwd_Avg_Bulk_Rate",
    "Bwd_Avg_Bytes/Bulk", "Bwd_Avg_Packets/Bulk", "Bwd_Avg_Bulk_Rate",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward", "act_data_pkt_fwd",
    "min_seg_size_forward", "Active_Mean", "Active_Std", "Active_Max",
    "Active_Min", "Idle_Std",
]
assert len(FEATURES) == 51

# Class order = sklearn LabelEncoder order of the shipped label_encoder.pkl.
CLASSES = ["benign", "bruteforce", "ddos", "dos", "portscan"]

# Sub-type id -> (name, 5-class name or None if outside the 5-class scope).
SUBTYPES = [
    ("BENIGN", "benign"),              # 0
    ("FTP-Patator", "bruteforce"),     # 1
    ("SSH-Patator", "bruteforce"),     # 2
    ("DDoS", "ddos"),                  # 3
    ("DoS Hulk", "dos"),               # 4
    ("DoS GoldenEye", "dos"),          # 5
    ("DoS slowloris", "dos"),          # 6
    ("DoS Slowhttptest", "dos"),       # 7
    ("PortScan", "portscan"),          # 8
    ("Bot", None),                     # 9  out of scope
    ("Web Attack Brute Force", None),  # 10 out of scope
    ("Web Attack XSS", None),          # 11 out of scope
    ("Web Attack Sql Injection", None),# 12 out of scope
    ("Heartbleed", None),              # 13 out of scope
]
SUBTYPE_NAMES = [s[0] for s in SUBTYPES]
N_IN_SCOPE_SUBTYPES = 9
SUBTYPE_TO_CLASS_ID = np.array(
    [CLASSES.index(c) if c else -1 for _, c in SUBTYPES], dtype=np.int8)


def clean_name(col: str) -> str:
    """CICFlowMeter header -> API-style name (strip, spaces to underscores)."""
    return col.strip().replace(" ", "_")


def label_to_subtype(label: str) -> int:
    """Map a raw label string (which may contain a mojibake dash) to a sub-type id."""
    s = label.strip()
    if s.startswith("Web Attack"):
        low = s.lower()
        return 10 if "brute" in low else 11 if "xss" in low else 12
    return SUBTYPE_NAMES.index(s)


def read_raw(csv_path: str | Path, features=FEATURES, chunksize: int = 250_000) -> tuple[np.ndarray, np.ndarray]:
    """Read only the needed columns as float32, chunk by chunk (memory-safe).

    Returns ``(X, subtype_ids)`` with ``X`` of shape (n_rows, n_features) in ``features`` order.
    """
    header = pd.read_csv(csv_path, nrows=0, encoding="latin-1").columns
    want = set(features)
    use = [c for c in header if clean_name(c) in want or c.strip() == "Label"]
    label_col = next(c for c in use if c.strip() == "Label")
    dtype = {c: "float32" for c in use if c != label_col}
    dtype[label_col] = str
    order = {clean_name(c): c for c in use if c != label_col}
    cols_in_order = [order[f] for f in features]
    blocks, subs = [], []
    reader = pd.read_csv(csv_path, usecols=use, dtype=dtype, encoding="latin-1", chunksize=chunksize,
                         na_values=["Infinity", "-Infinity", "inf", "-inf", "NaN"])
    for ch in reader:
        blocks.append(ch[cols_in_order].to_numpy(dtype=np.float32))
        subs.append(np.array([label_to_subtype(v) for v in ch[label_col].unique()], dtype=np.int8)[
            pd.Categorical(ch[label_col], categories=ch[label_col].unique()).codes])
    return np.concatenate(blocks), np.concatenate(subs)


def row_hash(X: np.ndarray | pd.DataFrame) -> np.ndarray:
    """64-bit hash of every row (float32 values). Collision odds for 2.5M rows ~1e-7."""
    df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    return pd.util.hash_pandas_object(df, index=False).to_numpy()


def prepare(csv_path: str | Path, out_npz: str | Path, report_json: str | Path | None = None,
            drop_conflicts: bool = True) -> dict:
    """Clean the raw CSV and write a compact dataset.

    Steps (all counted per sub-type in the returned report):
      1. read the 51 features as float32;
      2. drop rows with NaN/Inf in any feature;
      3. in-scope rows (9 sub-types -> 5 classes): drop exact duplicate feature vectors
         (keep first occurrence, i.e. earliest in file order) and drop every copy of a
         vector that appears with two different 5-class labels;
      4. out-of-scope rows (Bot, Web Attack x3, Heartbleed): only NaN drop + exact dedup;
         flagged if their vector also occurs in the in-scope data.
    File order is preserved (it is a time proxy used for grouped splitting).
    """
    Xv, sub = read_raw(csv_path)
    n_raw = len(Xv)
    report: dict = {"rows_raw": int(n_raw)}
    report["raw_per_subtype"] = {SUBTYPE_NAMES[i]: int((sub == i).sum()) for i in range(len(SUBTYPES))}

    bad = ~np.isfinite(Xv).all(axis=1)
    report["dropped_nan_inf_per_subtype"] = {SUBTYPE_NAMES[i]: int((bad & (sub == i)).sum())
                                             for i in range(len(SUBTYPES)) if (bad & (sub == i)).any()}
    raw_idx = np.arange(n_raw, dtype=np.int32)
    keep = ~bad
    Xv, sub, raw_idx = Xv[keep], sub[keep], raw_idx[keep]

    h = row_hash(Xv)
    in_scope = sub < N_IN_SCOPE_SUBTYPES
    cls = SUBTYPE_TO_CLASS_ID[sub]

    # in-scope: conflicts then first-occurrence dedup
    hs, cs = h[in_scope], cls[in_scope]
    pair = pd.DataFrame({"h": hs, "c": cs}).drop_duplicates()
    n_lab = pair.groupby("h")["c"].nunique()
    conflict_hashes = n_lab.index[n_lab.to_numpy() > 1].to_numpy()
    is_conflict = in_scope & np.isin(h, conflict_hashes)
    report["conflicting_vectors"] = int(len(conflict_hashes))
    report["conflict_rows_per_class"] = {CLASSES[c]: int((is_conflict & (cls == c)).sum()) for c in range(5)}
    cand = in_scope & ~is_conflict if drop_conflicts else in_scope.copy()   # diagnostic variant keeps conflicts (first occurrence wins)
    first = np.zeros(len(h), dtype=bool)
    idx_in = np.flatnonzero(in_scope)
    first[idx_in] = ~pd.Series(h[idx_in]).duplicated(keep="first").to_numpy()  # in-scope rows only
    keep_s = cand & first
    report["in_scope_rows_after_nan"] = {CLASSES[c]: int((in_scope & (cls == c)).sum()) for c in range(5)}
    report["in_scope_rows_after_conflict_drop"] = {CLASSES[c]: int((cand & (cls == c)).sum()) for c in range(5)}
    report["in_scope_rows_final"] = {CLASSES[c]: int((keep_s & (cls == c)).sum()) for c in range(5)}
    report["in_scope_final_per_subtype"] = {SUBTYPE_NAMES[i]: int((keep_s & (sub == i)).sum()) for i in range(N_IN_SCOPE_SUBTYPES)}

    # out-of-scope: exact dedup only
    oos = ~in_scope
    first_o = ~pd.Series(h[oos]).duplicated(keep="first").to_numpy()
    idx_o = np.flatnonzero(oos)[first_o]
    overlap = np.isin(h[idx_o], h[keep_s])
    report["oos_rows_final"] = {SUBTYPE_NAMES[i]: int((sub[idx_o] == i).sum()) for i in range(N_IN_SCOPE_SUBTYPES, len(SUBTYPES))}
    report["oos_rows_identical_to_in_scope_vector"] = int(overlap.sum())

    idx_s = np.flatnonzero(keep_s)
    np.savez_compressed(
        out_npz,
        X=Xv[idx_s], y=cls[idx_s].astype(np.int8), sub=sub[idx_s], raw_idx=raw_idx[idx_s],
        Xo=Xv[idx_o], subo=sub[idx_o], raw_idx_o=raw_idx[idx_o], overlap_o=overlap,
        features=np.array(FEATURES), classes=np.array(CLASSES),
    )
    report["rows_final_in_scope"] = int(len(idx_s))
    report["rows_final_oos"] = int(len(idx_o))
    if report_json:
        Path(report_json).write_text(json.dumps(report, indent=2))
    return report


def load_dataset(npz_path: str | Path) -> dict:
    z = np.load(npz_path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def naive_in_scope(csv_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """The 'naive' dataset a typical pipeline would build: only NaN/Inf rows are dropped; duplicates and
    conflicting rows are kept; out-of-scope classes are removed. File order preserved."""
    X, sub = read_raw(csv_path)
    keep = np.isfinite(X).all(axis=1) & (sub < N_IN_SCOPE_SUBTYPES)
    return X[keep], SUBTYPE_TO_CLASS_ID[sub[keep]].astype(np.int8)
