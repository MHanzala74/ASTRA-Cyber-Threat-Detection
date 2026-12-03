"""
Measure gas and latency of ThreatLog. Nothing here is estimated: every number in the output files
comes from transactions sent by this script.

    ganache --port 8545                          # or: anvil
    python scripts/benchmark_gas.py              # uses GANACHE_URL (default http://127.0.0.1:8545)
    python scripts/benchmark_gas.py --node eth-tester --n 20     # in-memory chain, quick

Writes docs/gas_benchmark.json and docs/gas_benchmark.md.

What is measured
  gas      deployment, addWriter, and logRecord in three variants (threat with explanation hash,
           threat without explanation, benign) - N transactions each, with distinct record hashes
  latency  chain write (send + wait for receipt) and the whole POST /predict request (in-process
           API, real model, N requests) with the chain attached and without it
Latency on a local development node says nothing about a public network; it only shows the cost of the
code path itself.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
os.environ.setdefault("LOG_LEVEL", "WARNING")
URL = "/api/v1"


def stats(xs: list[float], digits: int = 1) -> dict:
    xs = sorted(xs)
    p95 = xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]
    return {"n": len(xs), "min": round(xs[0], digits), "median": round(statistics.median(xs), digits),
            "mean": round(statistics.fmean(xs), digits), "p95": round(p95, digits), "max": round(xs[-1], digits)}


def connect(node: str):
    from web3 import EthereumTesterProvider, Web3
    from app.blockchain import load_contract_artifact
    w3 = Web3(EthereumTesterProvider()) if node == "eth-tester" else Web3(Web3.HTTPProvider(node))
    if not w3.is_connected():
        raise SystemExit(f"cannot connect to {node}")
    art = load_contract_artifact()
    factory = w3.eth.contract(abi=art["abi"], bytecode=art["bytecode"])
    tx = factory.constructor().transact({"from": w3.eth.accounts[0], "gas": 3_000_000})
    rc = w3.eth.wait_for_transaction_receipt(tx)
    return w3, w3.eth.contract(address=rc["contractAddress"], abi=art["abi"]), art, rc["gasUsed"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", default=os.getenv("GANACHE_URL", "http://127.0.0.1:8545"))
    ap.add_argument("--n", type=int, default=50, help="transactions / requests per scenario")
    ap.add_argument("--out", type=Path, default=ROOT / "docs")
    a = ap.parse_args()

    w3, contract, art, deploy_gas = connect(a.node)
    owner, other = w3.eth.accounts[0], w3.eth.accounts[1]

    from app.blockchain import blockchain
    from app.hashing import keccak_hex
    blockchain.attach(w3, contract, owner)

    add_gas = w3.eth.wait_for_transaction_receipt(contract.functions.addWriter(other).transact({"from": owner}))["gasUsed"]

    # ── gas + chain-write latency, three logRecord variants ──────────────────────────
    expl_hash = keccak_hex({"example": "explanation"})
    variants = {
        "threat_with_explanation": dict(model_id="xgb_shipped_cfg", verdict="dos", is_threat=True, explanation_hash=expl_hash),
        "threat_without_explanation": dict(model_id="rf_shipped_cfg", verdict="dos", is_threat=True, explanation_hash=None),
        "benign_with_explanation": dict(model_id="xgb_shipped_cfg", verdict="benign", is_threat=False, explanation_hash=expl_hash),
    }
    log_stats, counter = {}, 0
    for name, v in variants.items():
        gas, ms = [], []
        for _ in range(a.n):
            counter += 1
            rh = keccak_hex({"bench": counter})
            t0 = time.perf_counter()
            res = blockchain.log_record(rh, v["explanation_hash"], v["model_id"], "astra_v2", v["verdict"], v["is_threat"])
            ms.append((time.perf_counter() - t0) * 1000)
            gas.append(res["gas_used"])
        log_stats[name] = {"gas": stats(gas, 0), "write_latency_ms": stats(ms)}

    # ── whole API request latency, real model, with and without the chain ───────────────
    tmp = tempfile.mkdtemp()
    os.environ["AUDIT_JOURNAL_PATH"] = str(Path(tmp) / "journal.jsonl")
    from fastapi.testclient import TestClient
    from app.main import app
    fx = json.loads((ROOT / "tests" / "fixtures" / "real_flows.json").read_text())["flows"]
    dos = fx["dos"][0]["features"]

    def time_requests(model: str, flow: dict) -> list[float]:
        out = []
        for _ in range(a.n):
            t0 = time.perf_counter()
            r = c.post(f"{URL}/predict?model={model}", json=flow)
            out.append((time.perf_counter() - t0) * 1000)
            assert r.status_code == 200
        return out

    api = {}
    with TestClient(app) as c:
        c.post(f"{URL}/predict", json=dos)                      # warm-up (first request loads nothing new but warms caches)
        api["benign_flow_not_logged"] = stats(time_requests("xgb_shipped_cfg", fx["benign"][0]["features"]))
        api["threat_xgb_logged_with_explanation"] = stats(time_requests("xgb_shipped_cfg", dos))
        api["threat_rf_logged_without_explanation"] = stats(time_requests("rf_shipped_cfg", dos))
        blockchain.detach()
        api["threat_xgb_chain_not_connected"] = stats(time_requests("xgb_shipped_cfg", dos))

    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        commit = "unknown"
    import web3
    result = {
        "measured_on": date.today().isoformat(),
        "git_commit": commit,
        "node": "eth-tester (in-memory)" if a.node == "eth-tester" else w3.client_version,
        "web3_py": web3.__version__,
        "contract": {"compiler": art.get("compiler"), "bytecode_bytes": (len(art["bytecode"]) - 2) // 2},
        "transactions_per_scenario": a.n,
        "gas": {"deploy": deploy_gas, "addWriter": add_gas, "logRecord": {k: v["gas"] for k, v in log_stats.items()}},
        "chain_write_latency_ms": {k: v["write_latency_ms"] for k, v in log_stats.items()},
        "api_predict_latency_ms": api,
        "notes": [
            "Gas is what the EVM charged per transaction; no price or fiat conversion is given because none was measured.",
            "Latency is from a local development node and an in-process API client; it shows the cost of the code path, not of a public network.",
            "Record hashes are distinct per transaction; strings are the real model ids / verdicts.",
        ],
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "gas_benchmark.json").write_text(json.dumps(result, indent=2) + "\n")

    g = result["gas"]["logRecord"]
    md = [
        "# ThreatLog gas and latency (measured)", "",
        f"Measured {result['measured_on']} at commit `{commit}` on **{result['node']}** with web3.py {result['web3_py']}; "
        f"{a.n} transactions / requests per scenario. Produced by `scripts/benchmark_gas.py`; raw numbers in `gas_benchmark.json`.", "",
        f"Contract: {result['contract']['bytecode_bytes']} bytes of bytecode, compiled with {result['contract']['compiler']['version'] if result['contract']['compiler'] else 'unknown solc'}.", "",
        "## Gas", "",
        f"- Deployment: {deploy_gas:,}", f"- `addWriter`: {add_gas:,}", "",
        "| `logRecord` variant | min | median | mean | max |", "|---|---:|---:|---:|---:|",
    ]
    for k, v in g.items():
        md.append(f"| {k} | {v['min']:,} | {v['median']:,} | {v['mean']:,.0f} | {v['max']:,} |")
    md += ["", "## Latency (ms)", "", "| Scenario | median | p95 | max |", "|---|---:|---:|---:|"]
    for k, v in result["chain_write_latency_ms"].items():
        md.append(f"| chain write: {k} | {v['median']} | {v['p95']} | {v['max']} |")
    for k, v in api.items():
        md.append(f"| POST /predict: {k} | {v['median']} | {v['p95']} | {v['max']} |")
    md += ["", *[f"- {n}" for n in result["notes"]], ""]
    (a.out / "gas_benchmark.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
