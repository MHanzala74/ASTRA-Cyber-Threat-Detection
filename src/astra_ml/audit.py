"""Audit of ``cicids2017_cleaned.csv`` against the raw CICFlowMeter file.

The cleaned file contains benign rows that are absent from ``mydata.csv``. Before they are
used as an "unseen traffic" probe we test, as far as the available data allows, whether the
cleaned file leaves CICFlowMeter values untouched.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import clean_name, row_hash


def read_cleaned(csv_path, chunksize: int = 250_000):
    """Read cicids2017_cleaned.csv -> (X float32, feature names, labels, header-cleaned)."""
    header = pd.read_csv(csv_path, nrows=0).columns
    feats = [c for c in header if c != "Attack Type"]
    blocks, labs = [], []
    for ch in pd.read_csv(csv_path, dtype={**{c: "float32" for c in feats}, "Attack Type": str}, chunksize=chunksize):
        blocks.append(ch[feats].to_numpy(dtype=np.float32))
        labs.append(ch["Attack Type"].to_numpy())
    return np.concatenate(blocks), [clean_name(c) for c in feats], np.concatenate(labs)


def decimals_text(csv_path, col, nrows=None):
    """Number of digits after the decimal point in the *text* of one column (as written)."""
    s = pd.read_csv(csv_path, usecols=[col], dtype=str, nrows=nrows)[col]
    frac = s.str.split(".", n=1).str[1].fillna("")
    return frac.str.len().to_numpy()


def identity_pass_rates(df: pd.DataFrame, rtol: float = 1e-3) -> dict:
    """Fraction of rows obeying CICFlowMeter arithmetic identities (on shared columns only)."""
    def close(a, b):
        return np.isclose(a, b, rtol=rtol, atol=1e-3)
    out = {}
    nf = df["Total_Fwd_Packets"].clip(lower=1)
    out["Fwd_Packet_Length_Mean == TotalLenFwd/TotalFwdPackets"] = close(df["Fwd_Packet_Length_Mean"], df["Total_Length_of_Fwd_Packets"] / nf).mean()
    out["Packet_Length_Variance == Packet_Length_Std^2"] = close(df["Packet_Length_Variance"], df["Packet_Length_Std"] ** 2).mean()
    dur = df["Flow_Duration"].replace(0, np.nan)
    ok = (df["Flow_Duration"] > 0)
    out["Fwd_Packets/s == TotalFwdPackets/Flow_Duration*1e6 (duration>0)"] = close(df.loc[ok, "Fwd_Packets/s"], df.loc[ok, "Total_Fwd_Packets"] / dur[ok] * 1e6).mean()
    out["Subflow_Fwd_Bytes == Total_Length_of_Fwd_Packets"] = close(df["Subflow_Fwd_Bytes"], df["Total_Length_of_Fwd_Packets"]).mean()
    out["Fwd_IAT_Max <= Fwd_IAT_Total <= Flow_Duration"] = ((df["Fwd_IAT_Max"] <= df["Fwd_IAT_Total"] + 1) & (df["Fwd_IAT_Total"] <= df["Flow_Duration"] + 1)).mean()
    out["Min_Packet_Length <= Packet_Length_Mean <= Max_Packet_Length"] = ((df["Min_Packet_Length"] <= df["Packet_Length_Mean"] + 1e-3) & (df["Packet_Length_Mean"] <= df["Max_Packet_Length"] + 1e-3)).mean()
    m = df["Total_Fwd_Packets"] > 1
    out["Fwd_IAT_Mean == Fwd_IAT_Total/(TotalFwdPackets-1) (fwd pkts>1)"] = close(df.loc[m, "Fwd_IAT_Mean"], df.loc[m, "Fwd_IAT_Total"] / (df.loc[m, "Total_Fwd_Packets"] - 1)).mean()
    return {k: float(v) for k, v in out.items()}
