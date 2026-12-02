"""
Smoke test of the HTTP path against a REAL local node (Ganache or Anvil) - the pytest suite uses an
in-memory eth-tester chain, so this is the check that the same code works over JSON-RPC.

    ganache --port 8545            # or: anvil
    python scripts/smoke_http_chain.py            # GANACHE_URL defaults to http://127.0.0.1:8545

It deploys ThreatLog with deploy_contract.py, starts the API in-process against the node, sends one
real flow per exposed model, verifies the records, tampers with the journal and checks that verify
reports a mismatch, and checks that a non-writer account is rejected. Exit code 0 = all checks passed.
"""

import json
import os
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

URL = "/api/v1"
checks: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))
    print(("PASS  " if ok else "FAIL  ") + name)


def main() -> int:
    from deploy_contract import deploy
    addresses = deploy()
    if not addresses:
        print("deployment failed")
        return 1

    tmp = Path(tempfile.mkdtemp())
    os.environ["CONTRACT_ADDRESS"] = addresses["CONTRACT_ADDRESS"]
    os.environ["AUDIT_JOURNAL_PATH"] = str(tmp / "journal.jsonl")
    os.environ["LOG_LEVEL"] = "WARNING"

    from fastapi.testclient import TestClient
    from web3 import Web3

    from app.blockchain import REVERTS, blockchain
    from app.main import app

    flows = json.loads((ROOT / "tests" / "fixtures" / "real_flows.json").read_text())["flows"]
    dos = flows["dos"][0]["features"]

    with TestClient(app) as c:
        health = c.get(f"{URL}/health").json()
        check("API connected to the node over HTTP", health["blockchain_connected"])

        ids = {}
        for model in ["xgb_shipped_cfg", "lgbm_tuned", "rf_shipped_cfg", "fusion_shipped_cfg"]:
            r = c.post(f"{URL}/predict?model={model}", json=dos).json()
            ids[model] = r.get("audit_record_id")
            check(f"{model}: threat logged on-chain (record id {ids[model]})", r["is_threat"] and ids[model] is not None)
            check(f"{model}: verify = match", c.get(f"{URL}/blockchain/verify/{ids[model]}").json()["status"] == "match")

        journal = tmp / "journal.jsonl"
        entries = [json.loads(line) for line in journal.read_text().splitlines()]
        first = entries[0]
        check("journal entry of the default model has an explanation", first["explanation"] is not None)
        w3 = blockchain._w3
        events = blockchain._contract.events.RecordLogged().get_logs(from_block=0)
        check("one RecordLogged event per record", len(events) == len(ids))

        first["record"]["verdict"] = "benign"
        journal.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in entries))
        res = c.get(f"{URL}/blockchain/verify/{ids['xgb_shipped_cfg']}").json()
        check("tampered journal record -> verify = mismatch", res["status"] == "mismatch" and "record_hash" in res["mismatches"])

        stranger = w3.eth.accounts[1]
        try:
            blockchain._contract.functions.logRecord(b"\x01" * 32, b"\x00" * 32, "m", "v", "dos", True).transact({"from": stranger})
            check("non-writer account is rejected", False)
        except REVERTS:
            check("non-writer account is rejected", True)

        node = w3.client_version
    print(f"\nnode: {node}")
    failed = [n for n, ok in checks if not ok]
    print(f"{len(checks) - len(failed)}/{len(checks)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
