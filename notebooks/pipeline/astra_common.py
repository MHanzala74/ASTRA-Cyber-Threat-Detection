"""Shared helpers for the ASTRA research notebooks (06, 07).

Contents
--------
* data loading   : chunked, float32, exact-duplicate removal, cached as .npy
* protocols      : random split, temporal split, held-out attack variants
* metrics        : accuracy / macro-F1 / per-class precision-recall-F1
* perturbations  : Gaussian noise, feature masking, raw-space jitter, mixed augmentation
* models         : RF, ExtraTrees, XGBoost, LightGBM (scikit-learn style) and
                   MLP / 1D-CNN / CNN+self-attention (Keras) behind one predict_proba API
* novelty gates  : IsolationForest and autoencoder trained on benign traffic only
"""
from __future__ import annotations

import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

SEED = 42
CLASSES = ["benign", "bruteforce", "ddos", "dos", "portscan"]   # alphabetical = LabelEncoder order of the API
CLS2ID = {c: i for i, c in enumerate(CLASSES)}
HELD_OUT_VARIANTS = ["dos goldeneye", "ssh-patator"]

# The 51 CICFlowMeter features used by the ASTRA API (same order as app/models.py)
EXPECTED_COLS = [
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
assert len(EXPECTED_COLS) == 51

# raw CIC-IDS-2017 label (lower-case) -> ASTRA class; every other label is out of scope and dropped
LABEL_MAP = {
    "benign": "benign",
    "dos hulk": "dos", "dos goldeneye": "dos", "dos slowloris": "dos", "dos slowhttptest": "dos",
    "ddos": "ddos",
    "ftp-patator": "bruteforce", "ssh-patator": "bruteforce",
    "portscan": "portscan",
}


def _norm(c: str) -> str:
    return str(c).strip().replace(" ", "_")


_KEEP = set(EXPECTED_COLS) | {"Label"}


# --------------------------------------------------------------------------------------
# data loading
# --------------------------------------------------------------------------------------
def load_clean(data_dir, cache_dir=None, chunk: int = 250_000):
    """Load CIC-IDS-2017 CSV file(s) -> (X float32 [n, 51], y class names, v raw attack variant names).

    Rows keep their file (capture) order. Out-of-scope labels, NaN/Inf rows and exact duplicates
    (64-bit row hash over the 51 features + class) are removed. The result is cached as .npy files.
    """
    cache = Path(cache_dir) / "cic2017_clean" if cache_dir is not None else None
    if cache is not None and (cache / "X.npy").exists():
        return np.load(cache / "X.npy"), np.load(cache / "y.npy"), np.load(cache / "v.npy")

    files = sorted(Path(data_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No .csv files in {data_dir}. Set ASTRA_DATA_DIR to the dataset folder.")
    PX, PY, PV = [], [], []
    for f in files:
        for ch in pd.read_csv(f, usecols=lambda c: _norm(c) in _KEEP, encoding="latin-1",
                              low_memory=False, chunksize=chunk):
            ch.columns = [_norm(c) for c in ch.columns]
            ch = ch.loc[:, ~ch.columns.duplicated()]
            missing = [c for c in EXPECTED_COLS + ["Label"] if c not in ch.columns]
            if missing:
                raise ValueError(f"{f.name}: required columns missing, e.g. {missing[:5]}")
            lab = ch["Label"].astype(str).str.strip().str.lower()
            mapped = lab.map(LABEL_MAP)
            keep = mapped.notna()
            Xc = ch.loc[keep, EXPECTED_COLS].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            ok = Xc.notna().all(axis=1)
            PX.append(Xc[ok].to_numpy(dtype="float32"))
            PY.append(mapped[keep][ok].to_numpy(dtype=str))
            PV.append(lab[keep][ok].to_numpy(dtype=str))
    X, y, v = np.concatenate(PX), np.concatenate(PY), np.concatenate(PV)
    del PX, PY, PV
    codes = np.array([CLS2ID[c] for c in y], dtype="uint64")
    h = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy() ^ (codes * np.uint64(0x9E3779B97F4A7C15))
    dup = pd.Series(h).duplicated(keep="first").to_numpy()
    X, y, v = X[~dup], y[~dup], v[~dup]
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        np.save(cache / "X.npy", X); np.save(cache / "y.npy", y); np.save(cache / "v.npy", v)
    return X, y, v


# --------------------------------------------------------------------------------------
# evaluation protocols
# --------------------------------------------------------------------------------------
def random_split(y, test_size: float = 0.2, seed: int = SEED):
    """Stratified random split (the usual, optimistic protocol)."""
    from sklearn.model_selection import train_test_split
    tr, te = train_test_split(np.arange(len(y)), test_size=test_size, stratify=y, random_state=seed)
    return np.sort(tr), np.sort(te)


def temporal_split(y, eligible=None, frac: float = 0.8):
    """Per class: the first `frac` of the (eligible) rows in capture order -> train, the rest -> test."""
    tr, te = [], []
    for c in CLASSES:
        sel = (y == c) if eligible is None else ((y == c) & eligible)
        idx = np.where(sel)[0]
        cut = int(frac * len(idx))
        tr.append(idx[:cut]); te.append(idx[cut:])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(te))


def cap_per_class(idx, y, cap: int, seed: int = SEED):
    """Randomly keep at most `cap` training rows per class (cap <= 0 keeps everything)."""
    if cap <= 0:
        return idx
    rng = np.random.RandomState(seed)
    out = []
    for c in CLASSES:
        sel = idx[y[idx] == c]
        out.append(rng.choice(sel, cap, replace=False) if len(sel) > cap else sel)
    return np.sort(np.concatenate(out))


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------
def metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    benign = y_true == "benign"
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f.mean()), "macro_recall": float(r.mean()),
        "benign_false_alarm_rate": float((y_pred[benign] != "benign").mean()) if benign.any() else float("nan"),
        "attack_recall": float((y_pred[~benign] != "benign").mean()) if (~benign).any() else float("nan"),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(CLASSES)},
    }


def probs_to_labels(P):
    return np.array(CLASSES)[np.asarray(P).argmax(axis=1)]


def fuse(rf_labels, xgb_labels):
    """ASTRA fusion rule (app/routers/predict.py): agree -> label; one benign -> the threat; two threats -> RF."""
    rf_labels, xgb_labels = np.asarray(rf_labels), np.asarray(xgb_labels)
    out = rf_labels.copy()
    use_xgb = (rf_labels == "benign") & (xgb_labels != "benign")
    out[use_xgb] = xgb_labels[use_xgb]
    return out


# --------------------------------------------------------------------------------------
# perturbations (all in the RobustScaler space, i.e. in units of the training IQR, except jitter)
# --------------------------------------------------------------------------------------
def add_noise(Z, sigma, rng):
    return (Z + rng.normal(0.0, sigma, Z.shape)).astype(Z.dtype)


def mask_features(Z, p, rng):
    return np.where(rng.random(Z.shape) < p, 0.0, Z).astype(Z.dtype)


def jitter_raw(X, eps, rng):
    return (X * (1.0 + rng.uniform(-eps, eps, X.shape))).astype(X.dtype)


def mixed_perturbation(Z, rng, max_sigma: float = 0.1, max_mask: float = 0.2):
    """Per-row random mix of {clean, noise, masking, noise+masking}; used as training-time augmentation."""
    n = len(Z)
    mode = rng.integers(0, 4, n)
    sig = rng.uniform(0.02, max_sigma, (n, 1))
    p = rng.uniform(0.05, max_mask, (n, 1))
    noisy = Z + rng.normal(0.0, 1.0, Z.shape) * sig
    out = np.where(((mode == 1) | (mode == 3))[:, None], noisy, Z)
    m = rng.random(Z.shape) < p
    out = np.where(((mode == 2) | (mode == 3))[:, None] & m, 0.0, out)
    return out.astype(Z.dtype)


# --------------------------------------------------------------------------------------
# models (one predict_proba API, columns always follow CLASSES)
# --------------------------------------------------------------------------------------
def slog(Z):
    """Signed log1p: compresses the heavy tails of robust-scaled flow features for neural networks."""
    return np.sign(Z) * np.log1p(np.abs(Z))


class SkModel:
    """Tree ensembles: rf, et (ExtraTrees), xgb, lgbm."""

    def __init__(self, name: str, seed: int = SEED, n_jobs: int = -1):
        self.name, self.seed, self.n_jobs = name, seed, n_jobs

    def fit(self, Z, y_int, sample_weight=None):
        if self.name == "rf":
            from sklearn.ensemble import RandomForestClassifier
            m = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=self.seed, n_jobs=self.n_jobs)
        elif self.name == "et":
            from sklearn.ensemble import ExtraTreesClassifier
            m = ExtraTreesClassifier(n_estimators=100, class_weight="balanced", random_state=self.seed, n_jobs=self.n_jobs)
        elif self.name == "xgb":      # hyperparameters of the shipped API model
            from xgboost import XGBClassifier
            m = XGBClassifier(objective="multi:softprob", n_estimators=100, learning_rate=0.1, max_depth=6,
                              subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="mlogloss",
                              random_state=self.seed, n_jobs=self.n_jobs)
        elif self.name == "lgbm":
            from lightgbm import LGBMClassifier
            m = LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, class_weight="balanced",
                               random_state=self.seed, n_jobs=self.n_jobs, verbose=-1)
        else:
            raise ValueError(self.name)
        m.fit(Z, y_int, sample_weight=sample_weight) if sample_weight is not None else m.fit(Z, y_int)
        self.model = m
        return self

    def predict_proba(self, Z):
        P = np.zeros((len(Z), len(CLASSES)), np.float32)
        P[:, np.asarray(self.model.classes_, dtype=int)] = self.model.predict_proba(Z)
        return P


def build_keras(arch: str, n_feat: int = 51, n_cls: int = 5):
    import tensorflow as tf
    L = tf.keras.layers
    inp = L.Input((n_feat,))
    if arch == "mlp":
        x = L.Dense(128, activation="relu")(inp); x = L.BatchNormalization()(x); x = L.Dropout(0.2)(x)
        x = L.Dense(64, activation="relu")(x)
    elif arch == "cnn1d":
        x = L.Reshape((n_feat, 1))(inp)
        x = L.Conv1D(32, 3, padding="same", activation="relu")(x); x = L.BatchNormalization()(x)
        x = L.Conv1D(64, 3, padding="same", activation="relu")(x); x = L.BatchNormalization()(x)
        x = L.MaxPooling1D(2)(x)
        x = L.Conv1D(64, 3, padding="same", activation="relu")(x)
        x = L.Concatenate()([L.GlobalAveragePooling1D()(x), L.GlobalMaxPooling1D()(x)])
        x = L.Dense(64, activation="relu")(x); x = L.Dropout(0.2)(x)
    elif arch == "cnn_attn":
        x = L.Reshape((n_feat, 1))(inp)
        x = L.Conv1D(32, 3, padding="same", activation="relu")(x)
        x = L.Conv1D(64, 3, padding="same", activation="relu")(x)
        a = L.MultiHeadAttention(num_heads=2, key_dim=32)(x, x)          # self-attention across the 51 feature positions
        x = L.LayerNormalization()(L.Add()([x, a]))
        x = L.Concatenate()([L.GlobalAveragePooling1D()(x), L.GlobalMaxPooling1D()(x)])
        x = L.Dense(64, activation="relu")(x); x = L.Dropout(0.2)(x)
    else:
        raise ValueError(arch)
    out = L.Dense(n_cls, activation="softmax")(x)
    return tf.keras.Model(inp, out, name=arch)


class KerasModel:
    """mlp / cnn1d / cnn_attn trained with a manual mini-batch loop (optional on-the-fly augmentation)."""

    def __init__(self, arch: str, epochs: int = 8, batch: int = 512, lr: float = 1e-3, augment: bool = False,
                 seed: int = SEED):
        self.name, self.arch, self.epochs, self.batch, self.lr, self.augment, self.seed = arch, arch, epochs, batch, lr, augment, seed

    def fit(self, Z, y_int, sample_weight=None):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.model = build_keras(self.arch)
        self.model.compile(optimizer=tf.keras.optimizers.Adam(self.lr), loss="sparse_categorical_crossentropy")
        counts = np.bincount(y_int, minlength=len(CLASSES)).astype(float)
        cw = np.where(counts > 0, len(y_int) / (len(CLASSES) * np.maximum(counts, 1)), 0.0)
        w_all = cw[y_int].astype("float32") if sample_weight is None else sample_weight.astype("float32")
        n = len(Z)
        for ep in range(self.epochs):
            perm = rng.permutation(n)
            for i in range(0, n, self.batch):
                b = perm[i:i + self.batch]
                zb = Z[b]
                if self.augment:
                    zb = mixed_perturbation(zb, rng)
                self.model.train_on_batch(slog(zb), y_int[b], sample_weight=w_all[b])
        return self

    def predict_proba(self, Z):
        return np.concatenate([self.model.predict(slog(Z[i:i + 8192]), verbose=0) for i in range(0, len(Z), 8192)])


def make_model(name: str, augment: bool = False, epochs: int = 8):
    return KerasModel(name, epochs=epochs, augment=augment) if name in ("mlp", "cnn1d", "cnn_attn") else SkModel(name)


def fit_with_augmentation(name: str, Z, y_int, rng, epochs: int = 8):
    """Robust training: trees see the clean rows plus one randomly perturbed copy; Keras models augment each batch."""
    if name in ("mlp", "cnn1d", "cnn_attn"):
        return KerasModel(name, epochs=epochs, augment=True).fit(Z, y_int)
    Z2 = np.concatenate([Z, mixed_perturbation(Z, rng)])
    y2 = np.concatenate([y_int, y_int])
    return SkModel(name).fit(Z2, y2)


# --------------------------------------------------------------------------------------
# novelty gates: trained on benign traffic only, score = how unlike benign a flow looks
# --------------------------------------------------------------------------------------
class IsolationGate:
    def __init__(self, seed: int = SEED):
        self.seed = seed

    def fit(self, Z_benign):
        from sklearn.ensemble import IsolationForest
        self.m = IsolationForest(n_estimators=200, max_samples=512, random_state=self.seed, n_jobs=-1).fit(Z_benign)
        return self

    def score(self, Z):
        return -self.m.score_samples(Z)


class AutoencoderGate:
    def __init__(self, epochs: int = 10, seed: int = SEED):
        self.epochs, self.seed = epochs, seed

    def fit(self, Z_benign):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(self.seed)
        L = tf.keras.layers
        inp = L.Input((Z_benign.shape[1],))
        x = L.Dense(32, activation="relu")(inp); x = L.Dense(12, activation="relu")(x)
        x = L.Dense(32, activation="relu")(x); out = L.Dense(Z_benign.shape[1])(x)
        self.m = tf.keras.Model(inp, out)
        self.m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
        S = slog(Z_benign)
        self.m.fit(S, S, epochs=self.epochs, batch_size=512, verbose=0)
        return self

    def score(self, Z):
        S = slog(Z)
        out = np.concatenate([self.m.predict(S[i:i + 8192], verbose=0) for i in range(0, len(S), 8192)])
        return ((S - out) ** 2).mean(axis=1)


def threshold_at_fpr(benign_val_scores, fpr: float = 0.01):
    """Score threshold that flags `fpr` of held-out benign flows."""
    return float(np.quantile(benign_val_scores, 1.0 - fpr))


class Timer:
    def __enter__(self):
        self.t = time.time(); return self

    def __exit__(self, *a):
        self.seconds = time.time() - self.t
