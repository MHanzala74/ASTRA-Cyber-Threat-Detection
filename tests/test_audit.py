"""
Audit log tests: journal + chain + verify, including tamper detection and the end-to-end story.

Flows are real CIC-IDS-2017 rows used as plumbing fixtures (tests/fixtures/real_flows.json);
these tests check the audit wiring, not detection accuracy.
"""
import json

import pytest

from app.blockchain import ZERO_HASH
from app.explain import explanation_hash
from app.hashing import keccak_hex

URL = "/api/v1"


def read_journal(chain) -> list[dict]:
    return [json.loads(line) for line in chain.journal.read_text().splitlines() if line.strip()]


def write_journal(chain, entries: list[dict]) -> None:
    chain.journal.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in entries))


# ── the end-to-end story ─────────────────────────────────────────────
def test_end_to_end_threat_is_logged_with_explanation_verified_and_tamper_detected(client, chain, real_flows):
    # 1. a flow the default model (xgb_shipped_cfg) classifies as a threat
    pred = client.post(f"{URL}/predict", json=real_flows["dos"][0]).json()
    assert pred["model_id"] == "xgb_shipped_cfg" and pred["is_threat"] and pred["verdict"] == "dos"
    rid = pred["audit_record_id"]
    assert rid == 0

    # 2. the journal holds the record AND its explanation (top features with SHAP values, class, probability)
    (entry,) = read_journal(chain)
    record, expl = entry["record"], entry["explanation"]
    assert record["explanation_status"] == "included" and record["verdict"] == "dos"
    assert expl["target_class"] == "dos" and expl["model_probability"] == pytest.approx(pred["confidence"], abs=1e-3)
    assert len(expl["top_features"]) == 8
    assert all({"feature", "value", "contribution", "direction"} <= set(f) for f in expl["top_features"])
    assert "TreeSHAP" in expl["method"]

    # 3. a transaction on the chain whose hashes match the journal
    onchain = chain.contract.functions.getRecord(rid).call()
    assert "0x" + onchain[0].hex() == keccak_hex(record)
    assert "0x" + onchain[1].hex() == explanation_hash(expl) == record["explanation_hash"]
    assert (onchain[2], onchain[3], onchain[4], onchain[5]) == ("xgb_shipped_cfg", "astra_v2", "dos", True)
    events = chain.contract.events.RecordLogged().get_logs(from_block=0)
    assert len(events) == 1 and events[0]["args"]["id"] == rid
    assert events[0]["transactionHash"].hex() == entry["tx_hash"].removeprefix("0x")

    # 4. verify reports "match"
    ok = client.get(f"{URL}/blockchain/verify/{rid}").json()
    assert ok["status"] == "match" and ok["mismatches"] == [] and ok["explanation_checked"] is True

    # 5. tamper with the journal: change the verdict of the record -> mismatch
    entry["record"]["verdict"] = "benign"
    entry["record"]["is_threat"] = False
    write_journal(chain, [entry])
    bad = client.get(f"{URL}/blockchain/verify/{rid}").json()
    assert bad["status"] == "mismatch" and "record_hash" in bad["mismatches"]

    # 6. tamper only with the explanation (a SHAP value) -> mismatch too
    entry["record"]["verdict"], entry["record"]["is_threat"] = "dos", True      # restore the record
    entry["explanation"]["top_features"][0]["contribution"] += 1.0
    write_journal(chain, [entry])
    bad2 = client.get(f"{URL}/blockchain/verify/{rid}").json()
    assert bad2["status"] == "mismatch" and bad2["mismatches"] == ["explanation"]


# ── explanations are part of every logged record ─────────────────────
@pytest.mark.parametrize("model_id", ["xgb_shipped_cfg", "lgbm_tuned"])
def test_every_logged_threat_of_an_explainable_model_has_an_explanation(client, chain, real_flows, model_id):
    for cls in ["bruteforce", "ddos", "dos", "portscan"]:
        r = client.post(f"{URL}/predict?model={model_id}", json=real_flows[cls][0]).json()
        if r["is_threat"]:
            assert r["audit_record_id"] is not None
    entries = read_journal(chain)
    assert entries
    for e in entries:
        assert e["record"]["explanation_status"] == "included" and e["explanation"]["top_features"]
        assert client.get(f"{URL}/blockchain/verify/{e['record_id']}").json()["status"] == "match"


@pytest.mark.parametrize("model_id", ["rf_shipped_cfg", "fusion_shipped_cfg"])
def test_non_explainable_model_says_so_and_chain_hash_is_zero(client, chain, real_flows, model_id):
    r = client.post(f"{URL}/predict?model={model_id}", json=real_flows["dos"][0]).json()
    assert r["is_threat"] and r["audit_record_id"] == 0
    (entry,) = read_journal(chain)
    assert entry["record"]["explanation_status"] == "not_explainable"
    assert entry["record"]["explanation_hash"] is None and entry["explanation"] is None
    assert "0x" + chain.contract.functions.getRecord(0).call()[1].hex() == ZERO_HASH
    assert client.get(f"{URL}/blockchain/verify/0").json()["status"] == "match"


def test_removing_the_explanation_from_the_journal_is_detected(client, chain, real_flows):
    client.post(f"{URL}/predict", json=real_flows["dos"][0])
    (entry,) = read_journal(chain)
    entry["explanation"] = None
    write_journal(chain, [entry])
    res = client.get(f"{URL}/blockchain/verify/0").json()
    assert res["status"] == "mismatch" and "explanation_missing" in res["mismatches"]


# ── what gets logged ─────────────────────────────────────────────────
def test_benign_flows_are_not_logged_by_default(client, chain, real_flows):
    r = client.post(f"{URL}/predict", json=real_flows["benign"][0]).json()
    assert r["verdict"] == "benign" and r["audit_record_id"] is None
    assert chain.contract.functions.totalRecords().call() == 0


def test_benign_flows_are_logged_when_switched_on(client, chain, real_flows, monkeypatch):
    monkeypatch.setenv("LOG_BENIGN", "true")
    r = client.post(f"{URL}/predict", json=real_flows["benign"][0]).json()
    assert r["audit_record_id"] == 0
    rec = chain.contract.functions.getRecord(0).call()
    assert rec[4] == "benign" and rec[5] is False
    assert chain.contract.functions.threatCount().call() == 0
    assert client.get(f"{URL}/blockchain/verify/0").json()["status"] == "match"


def test_batch_logs_threats_only(client, chain, real_flows):
    flows = [real_flows[c][0] for c in ["benign", "dos", "ddos", "portscan"]]
    out = client.post(f"{URL}/predict/batch", json={"flows": flows}).json()
    assert out["threats_found"] == 3
    assert [r["audit_record_id"] for r in out["results"]] == [None, 0, 1, 2]
    assert all(e["record"]["explanation_status"] == "included" for e in read_journal(chain))


def test_detection_still_works_without_a_chain(client, real_flows):
    r = client.post(f"{URL}/predict", json=real_flows["dos"][0]).json()
    assert r["is_threat"] and r["audit_record_id"] is None
    assert client.get(f"{URL}/blockchain/verify/0").status_code == 503


# ── verify endpoints ─────────────────────────────────────────────────
def test_verify_unknown_and_missing_entries(client, chain, real_flows):
    assert client.get(f"{URL}/blockchain/verify/7").json()["status"] == "not_on_chain"
    client.post(f"{URL}/predict", json=real_flows["dos"][0])
    chain.journal.unlink()
    assert client.get(f"{URL}/blockchain/verify/0").json()["status"] == "not_in_journal"


def test_verify_a_submitted_record(client, chain, real_flows):
    client.post(f"{URL}/predict", json=real_flows["dos"][0])
    (entry,) = read_journal(chain)
    body = {"record_id": 0, "record": entry["record"], "explanation": entry["explanation"]}
    assert client.post(f"{URL}/blockchain/verify", json=body).json()["status"] == "match"
    body["record"] = {**entry["record"], "severity": "none"}
    res = client.post(f"{URL}/blockchain/verify", json=body).json()
    assert res["status"] == "mismatch" and "record_hash" in res["mismatches"]


def test_blockchain_status_and_logs_endpoints(client, chain, real_flows):
    client.post(f"{URL}/predict", json=real_flows["dos"][0])
    st = client.get(f"{URL}/blockchain/status").json()
    assert st["status"] == "connected" and st["total_records"] == 1 and st["threat_count"] == 1
    assert st["writer_authorised"] is True
    logs = client.get(f"{URL}/blockchain/logs").json()
    assert logs["total"] == 1 and logs["logs"][0]["verdict"] == "dos"
    assert client.get(f"{URL}/blockchain/logs/5").status_code == 404
