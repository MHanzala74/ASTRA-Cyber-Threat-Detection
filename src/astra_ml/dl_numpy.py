"""NumPy-only inference for the JAX-trained networks (so the pinned environment needs no DL framework)."""
from __future__ import annotations

import json

import numpy as np


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def preprocess(X, mu, sd):
    Z = (signed_log1p(X.astype(np.float64)) - mu) / sd
    return np.clip(Z, -10, 10)


def _ln(x, g, b):
    m = x.mean(-1, keepdims=True)
    v = x.var(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * g + b


def _conv1d_same(h, W, b):
    """h: (B, L, Cin), W: (k, Cin, Cout); stride 1, 'SAME' padding (odd k), matches jax.lax.conv_general_dilated."""
    k = W.shape[0]
    pad = (k - 1) // 2
    hp = np.pad(h, ((0, 0), (pad, k - 1 - pad), (0, 0)))
    n = h.shape[1]
    return sum(hp[:, t:t + n, :] @ W[t] for t in range(k)) + b


def forward(P: dict, cfg: dict, Z: np.ndarray) -> np.ndarray:
    L = cfg["n_layers"]
    if cfg["arch"] == "cnn":
        h = Z[:, :, None]
        for i in range(L):
            h = np.maximum(_conv1d_same(h, P[f"Wc{i}"], P[f"bc{i}"]), 0)
        h = np.maximum(h.reshape(h.shape[0], -1) @ P["Wd"] + P["bd"], 0)
        return h @ P["Wo"] + P["bo"]
    if cfg["arch"] == "mlp":
        h = Z
        for i in range(L):
            h = np.maximum(h @ P[f"W{i}"] + P[f"b{i}"], 0)
        return h @ P["Wo"] + P["bo"]
    h = Z @ P["W_in"] + P["b_in"]
    for i in range(L):
        u = _ln(h, P[f"g{i}"], P[f"be{i}"])
        u = np.maximum(u @ P[f"Wa{i}"] + P[f"ba{i}"], 0)
        h = h + u @ P[f"Wb{i}"] + P[f"bb{i}"]
    return _ln(h, P["g_out"], P["be_out"]) @ P["Wo"] + P["bo"]


def load(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    cfg = json.loads(str(z["cfg_json"]))
    P = {k: z[k].astype(np.float64) for k in z.files if k not in ("mu", "sd", "cfg_json") and not k.startswith("proba_")}
    return {"P": P, "cfg": cfg, "mu": z["mu"].astype(np.float64), "sd": z["sd"].astype(np.float64)}


def predict_proba(model: dict, X: np.ndarray, batch: int = 100_000) -> np.ndarray:
    out = []
    for i in range(0, len(X), batch):
        lg = forward(model["P"], model["cfg"], preprocess(X[i:i + batch], model["mu"], model["sd"]))
        lg = lg - lg.max(1, keepdims=True)
        e = np.exp(lg)
        out.append(e / e.sum(1, keepdims=True))
    return np.concatenate(out)
