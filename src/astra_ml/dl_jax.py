"""Tabular deep learning for ASTRA (JAX, CPU). Runs in its own virtualenv (see requirements-dl.txt).

Two architectures share one random-search space: a plain ReLU MLP and a pre-LayerNorm residual MLP.
Inputs: signed log1p -> standardisation (fit on the training rows only) -> clipped to +-10.
Training: AdamW, cosine learning-rate decay, optional class weighting, fixed epoch count
(no early stopping, so the validation set is only used for model selection, like for the trees).

CLI
  python dl_jax.py tune --data tune.npz --trials 10 --seed 0 --out tune_dl.json
  python dl_jax.py fit  --data fit.npz  --config cfg.json --out model.npz
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

K = 5


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def fit_preproc(X):
    Z = slog(X.astype(np.float64))
    mu, sd = Z.mean(0), Z.std(0)
    sd[sd < 1e-6] = 1.0
    return mu, sd


def preproc(X, mu, sd):
    return np.clip((slog(X.astype(np.float64)) - mu) / sd, -10, 10).astype(np.float32)


def class_weights(y, mode):
    n = np.bincount(y, minlength=K).astype(np.float64)
    n[n == 0] = 1
    w = {"none": np.ones(K), "sqrt": np.sqrt(n.sum() / (K * n)), "balanced": n.sum() / (K * n)}[mode]
    sw = w[y]
    return (sw / sw.mean()).astype(np.float32)


def macro_f1(y, p):
    cm = np.bincount(y.astype(np.int64) * K + p, minlength=K * K).reshape(K, K).astype(float)
    tp = np.diag(cm)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(K), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(K), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    return float(f1.mean()), f1.tolist()


def sample_config(rng):
    ch = lambda xs: xs[int(rng.integers(len(xs)))]
    return {"arch": ch(["mlp", "res"]), "n_layers": ch([2, 3, 4]), "width": ch([128, 256, 512]),
            "dropout": ch([0.0, 0.1, 0.3]), "lr": float(np.exp(rng.uniform(np.log(3e-4), np.log(5e-3)))),
            "weight_decay": ch([0.0, 1e-5, 1e-4, 1e-3]), "batch_size": ch([512, 1024, 2048]),
            "epochs": ch([10, 20, 30]), "class_weight": ch(["none", "sqrt", "balanced"])}


def _setup_jax():
    import jax
    import jax.numpy as jnp
    return jax, jnp


def init_params(jax, jnp, key, d_in, cfg):
    w, L = cfg["width"], cfg["n_layers"]
    ks = jax.random.split(key, 2 * L + 3)
    dense = lambda k, a, b: (jax.random.normal(k, (a, b)) * np.sqrt(2.0 / a), jnp.zeros(b))
    P = {}
    if cfg["arch"] == "cnn":      # 1D convolution over the feature positions (input = (batch, 51, 1))
        C, k = cfg["channels"], cfg.get("kernel", 3)
        cin = 1
        for i in range(L):
            P[f"Wc{i}"] = jax.random.normal(ks[i], (k, cin, C)) * np.sqrt(2.0 / (k * cin))
            P[f"bc{i}"] = jnp.zeros(C)
            cin = C
        P["Wd"], P["bd"] = dense(ks[L], d_in * C, w)
        P["Wo"], P["bo"] = dense(ks[-1], w, K)
        return P
    if cfg["arch"] == "mlp":
        dims = [d_in] + [w] * L
        for i in range(L):
            P[f"W{i}"], P[f"b{i}"] = dense(ks[i], dims[i], dims[i + 1])
        P["Wo"], P["bo"] = dense(ks[-1], w, K)
    else:
        P["W_in"], P["b_in"] = dense(ks[0], d_in, w)
        for i in range(L):
            P[f"g{i}"], P[f"be{i}"] = jnp.ones(w), jnp.zeros(w)
            P[f"Wa{i}"], P[f"ba{i}"] = dense(ks[1 + 2 * i], w, w)
            Wb, bb = dense(ks[2 + 2 * i], w, w)
            P[f"Wb{i}"], P[f"bb{i}"] = Wb * 0.3, bb
        P["g_out"], P["be_out"] = jnp.ones(w), jnp.zeros(w)
        P["Wo"], P["bo"] = dense(ks[-1], w, K)
    return P


def make_forward(jax, jnp, cfg):
    L, p, arch = cfg["n_layers"], cfg["dropout"], cfg["arch"]

    def ln(x, g, b):
        m = x.mean(-1, keepdims=True)
        v = x.var(-1, keepdims=True)
        return (x - m) / jnp.sqrt(v + 1e-5) * g + b

    def drop(h, key):
        keep = jax.random.bernoulli(key, 1 - p, h.shape)
        return jnp.where(keep, h / (1 - p), 0.0)

    def forward_cnn(P, x, key=None, train=False):
        h = x[:, :, None]
        for i in range(L):
            h = jax.lax.conv_general_dilated(h, P[f"Wc{i}"], (1,), "SAME", dimension_numbers=("NWC", "WIO", "NWC")) + P[f"bc{i}"]
            h = jax.nn.relu(h)
        h = jax.nn.relu(h.reshape(h.shape[0], -1) @ P["Wd"] + P["bd"])
        if train and p > 0:
            key, k2 = jax.random.split(key)
            h = drop(h, k2)
        return h @ P["Wo"] + P["bo"]

    def forward(P, x, key=None, train=False):
        if arch == "mlp":
            h = x
            for i in range(L):
                h = jax.nn.relu(h @ P[f"W{i}"] + P[f"b{i}"])
                if train and p > 0:
                    key, k = jax.random.split(key)
                    h = drop(h, k)
            return h @ P["Wo"] + P["bo"]
        h = x @ P["W_in"] + P["b_in"]
        for i in range(L):
            u = jax.nn.relu(ln(h, P[f"g{i}"], P[f"be{i}"]) @ P[f"Wa{i}"] + P[f"ba{i}"])
            if train and p > 0:
                key, k = jax.random.split(key)
                u = drop(u, k)
            h = h + u @ P[f"Wb{i}"] + P[f"bb{i}"]
        return ln(h, P["g_out"], P["be_out"]) @ P["Wo"] + P["bo"]

    return forward_cnn if arch == "cnn" else forward


def train(Xtr, ytr, cfg, seed=0, log=None, max_seconds=None, partial_ok=False):
    """Train one network. Returns (params as numpy dict, mu, sd, fit_seconds)."""
    jax, jnp = _setup_jax()
    mu, sd = fit_preproc(Xtr)
    Z = jnp.asarray(preproc(Xtr, mu, sd))
    y = jnp.asarray(ytr.astype(np.int32))
    w = jnp.asarray(class_weights(ytr, cfg["class_weight"]))
    n, bs, epochs = len(ytr), cfg["batch_size"], cfg["epochs"]
    steps_per_epoch = n // bs
    n_steps = steps_per_epoch * epochs
    forward = make_forward(jax, jnp, cfg)
    P = init_params(jax, jnp, jax.random.PRNGKey(seed), Z.shape[1], cfg)
    m = jax.tree_util.tree_map(jnp.zeros_like, P)
    v = jax.tree_util.tree_map(jnp.zeros_like, P)
    lr0, wd = cfg["lr"], cfg["weight_decay"]
    b1, b2, eps = 0.9, 0.999, 1e-8

    def loss_fn(P, xb, yb, wb, key):
        lp = jax.nn.log_softmax(forward(P, xb, key, True))
        return (-(lp[jnp.arange(xb.shape[0]), yb]) * wb).mean()

    @jax.jit
    def step(P, m, v, t, xb, yb, wb, key):
        loss, g = jax.value_and_grad(loss_fn)(P, xb, yb, wb, key)
        lr = lr0 * 0.5 * (1 + jnp.cos(jnp.pi * t / n_steps))
        t1 = t + 1.0
        m = jax.tree_util.tree_map(lambda a, b: b1 * a + (1 - b1) * b, m, g)
        v = jax.tree_util.tree_map(lambda a, b: b2 * a + (1 - b2) * b * b, v, g)
        newP = {}
        for k in P:
            upd = (m[k] / (1 - b1 ** t1)) / (jnp.sqrt(v[k] / (1 - b2 ** t1)) + eps)
            if k.startswith("W"):
                upd = upd + wd * P[k]
            newP[k] = P[k] - lr * upd
        return newP, m, v, loss

    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed + 1)
    t0, t = time.time(), 0.0
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot = 0.0
        for b in range(steps_per_epoch):
            idx = perm[b * bs:(b + 1) * bs]
            key, k = jax.random.split(key)
            P, m, v, loss = step(P, m, v, t, Z[idx], y[idx], w[idx], k)
            t += 1.0
            tot += float(loss) if b % 50 == 0 else 0.0
            if max_seconds and b % 50 == 0 and time.time() - t0 > max_seconds:
                if partial_ok:   # diagnostic only: return the partially trained network
                    return {k: np.asarray(x) for k, x in P.items()}, mu, sd, time.time() - t0, {"steps_done": int(t), "steps_planned": int(n_steps)}
                raise TimeoutError(f"exceeded {max_seconds}s at epoch {ep + 1}, step {int(t)}/{int(n_steps)}")
        if log:
            log(f"  epoch {ep + 1}/{epochs} loss~{tot / max(1, steps_per_epoch // 50):.4f} ({time.time() - t0:.0f}s)")
    return {k: np.asarray(x) for k, x in P.items()}, mu, sd, time.time() - t0


def predict_proba(P, cfg, mu, sd, X, batch=65536):
    jax, jnp = _setup_jax()
    forward = make_forward(jax, jnp, cfg)
    Pj = {k: jnp.asarray(v) for k, v in P.items()}
    f = jax.jit(lambda x: jax.nn.softmax(forward(Pj, x)))
    out = [np.asarray(f(jnp.asarray(preproc(X[i:i + batch], mu, sd)))) for i in range(0, len(X), batch)]
    return np.concatenate(out)


def cmd_tune(a):
    """Resumable random search: one JSON line per finished trial is appended to ``<out>.jsonl``."""
    import os
    z = np.load(a.data)
    Xtr, ytr, Xva, yva = z["Xtr"], z["ytr"], z["Xva"], z["yva"]
    jl = a.out + ".jsonl"
    done = {}
    if os.path.exists(jl):
        done = {r["trial"]: r for r in map(json.loads, filter(str.strip, open(jl)))}
    rng = np.random.default_rng(a.seed)
    fh = open(jl, "a")
    for i in range(a.trials):
        cfg = sample_config(rng)  # always draw -> stable RNG stream on resume
        if i in done:
            continue
        t_start = time.time()
        try:
            P, mu, sd, secs = train(Xtr, ytr, cfg, seed=a.seed + i, max_seconds=a.max_seconds)
            pr = predict_proba(P, cfg, mu, sd, Xva)
            f1, per = macro_f1(yva, pr.argmax(1))
            row = {"family": "dl", "trial": i, "config": cfg, "val_macro_f1": f1, "val_f1_per_class": per,
                   "fit_seconds": round(secs, 1), "n_train": int(len(ytr)), "n_val": int(len(yva))}
        except TimeoutError as e:   # per-trial wall-clock cap: counted in the budget, excluded from ranking
            row = {"family": "dl", "trial": i, "config": cfg, "val_macro_f1": -1.0, "val_f1_per_class": [],
                   "aborted": True, "abort_reason": str(e), "fit_seconds": round(time.time() - t_start, 1),
                   "n_train": int(len(ytr)), "n_val": int(len(yva))}
        fh.write(json.dumps(row) + "\n"); fh.flush()
        print(json.dumps(row), flush=True)
    rows = [json.loads(l) for l in open(jl) if l.strip()]
    json.dump({"trials": rows, "best": max((r for r in rows if not r.get("aborted")), key=lambda r: r["val_macro_f1"])}, open(a.out, "w"), indent=1)


def cmd_fit(a):
    z = np.load(a.data)
    cfg = json.load(open(a.config))
    P, mu, sd, secs = train(z["Xtr"], z["ytr"], cfg, seed=a.seed, log=lambda s: print(s, flush=True))
    out = {k: v for k, v in P.items()}
    out.update(mu=mu, sd=sd, cfg_json=np.array(json.dumps(cfg)), fit_seconds=np.array(secs))
    for k in z.files:
        if k.startswith("eval_"):
            out["proba_" + k[5:]] = predict_proba(P, cfg, mu, sd, z[k]).astype(np.float32)
    np.savez_compressed(a.out, **out)
    print(f"fit done in {secs:.0f}s", flush=True)


def cmd_partial(a):
    """Diagnostic: re-run one trial's config/seed under the time cap and score the partially trained network."""
    z = np.load(a.data)
    rng = np.random.default_rng(a.seed)
    for i in range(a.trial + 1):
        cfg = sample_config(rng)
    P, mu, sd, secs, info = train(z["Xtr"], z["ytr"], cfg, seed=a.seed + a.trial, max_seconds=a.max_seconds, partial_ok=True)
    pr = predict_proba(P, cfg, mu, sd, z["Xva"])
    f1, per = macro_f1(z["yva"], pr.argmax(1))
    json.dump({"trial": a.trial, "partial_val_macro_f1": f1, "partial_val_f1_per_class": per, "fit_seconds": round(secs, 1), **info,
               "note": "measured in a re-run of the same config and seed, stopped by the same wall-clock cap; not used for ranking"},
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("tune"); t.add_argument("--data"); t.add_argument("--trials", type=int, default=10)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--out")
    t.add_argument("--max-seconds", type=float, default=600.0)
    q = sp.add_parser("partial"); q.add_argument("--data"); q.add_argument("--trial", type=int); q.add_argument("--seed", type=int, default=0)
    q.add_argument("--max-seconds", type=float, default=600.0); q.add_argument("--out")
    f = sp.add_parser("fit"); f.add_argument("--data"); f.add_argument("--config"); f.add_argument("--out")
    f.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"tune": cmd_tune, "fit": cmd_fit, "partial": cmd_partial}[a.cmd](a)

