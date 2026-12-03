import json
import os
import warnings
from pathlib import Path

import pytest

warnings.filterwarnings("ignore")

# Must be set before `app` is imported (settings are read at import time).
os.environ["LOG_LEVEL"] = "WARNING"
os.environ["CONTRACT_ADDRESS"] = ""          # tests attach their own in-memory chain
os.environ["LOG_BENIGN"] = "false"           # default behaviour; tests switch it on explicitly
os.environ["DEFAULT_MODEL"] = "xgb_shipped_cfg"

FIXTURES = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def real_flows() -> dict:
    """{class: [feature dict, ...]} - real CIC-IDS-2017 flows; plumbing fixtures, not an accuracy test."""
    doc = json.loads((FIXTURES / "real_flows.json").read_text())
    return {cls: [f["features"] for f in flows] for cls, flows in doc["flows"].items()}


@pytest.fixture(scope="session")
def registry():
    from app.models import model_registry
    model_registry.load()
    return model_registry


@pytest.fixture()
def chain(tmp_path, monkeypatch):
    """In-memory EVM (eth-tester) with ThreatLog deployed; the first account is owner and writer."""
    from web3 import EthereumTesterProvider, Web3

    from app.blockchain import blockchain, load_contract_artifact

    monkeypatch.setenv("AUDIT_JOURNAL_PATH", str(tmp_path / "journal.jsonl"))
    w3 = Web3(EthereumTesterProvider())
    art = load_contract_artifact()
    factory = w3.eth.contract(abi=art["abi"], bytecode=art["bytecode"])
    tx = factory.constructor().transact({"from": w3.eth.accounts[0]})
    addr = w3.eth.wait_for_transaction_receipt(tx)["contractAddress"]
    contract = w3.eth.contract(address=addr, abi=art["abi"])
    blockchain.attach(w3, contract, w3.eth.accounts[0])
    yield type("Chain", (), {"w3": w3, "contract": contract, "accounts": w3.eth.accounts,
                             "journal": tmp_path / "journal.jsonl"})
    blockchain.detach()


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from app.main import app
    with TestClient(app) as c:
        yield c
