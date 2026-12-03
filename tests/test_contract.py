"""ThreatLog contract tests on an in-memory EVM (eth-tester): access control, data model, events."""
import pytest
from app.blockchain import REVERTS

H1, H2, Z = b"\x01" * 32, b"\x02" * 32, b"\x00" * 32


def _log(chain, sender, rh=H1, eh=H2, threat=True):
    return chain.contract.functions.logRecord(rh, eh, "xgb_shipped_cfg", "astra_v2", "dos", threat).transact({"from": sender})


def test_deployer_is_owner_and_writer(chain):
    c = chain.contract.functions
    assert c.owner().call() == chain.accounts[0] and c.isWriter(chain.accounts[0]).call()
    assert not c.isWriter(chain.accounts[1]).call()


def test_stranger_cannot_write(chain):
    with pytest.raises(REVERTS, match="Not an authorised writer"):
        _log(chain, chain.accounts[1])
    assert chain.contract.functions.totalRecords().call() == 0


def test_only_owner_manages_writers(chain):
    f = chain.contract.functions
    with pytest.raises(REVERTS, match="Not owner"):
        f.addWriter(chain.accounts[2]).transact({"from": chain.accounts[1]})
    f.addWriter(chain.accounts[1]).transact({"from": chain.accounts[0]})
    _log(chain, chain.accounts[1])                                   # now allowed
    f.removeWriter(chain.accounts[1]).transact({"from": chain.accounts[0]})
    with pytest.raises(REVERTS, match="Not an authorised writer"):
        _log(chain, chain.accounts[1])


def test_record_fields_and_event(chain):
    tx = _log(chain, chain.accounts[0])
    receipt = chain.w3.eth.wait_for_transaction_receipt(tx)
    ev = chain.contract.events.RecordLogged().process_receipt(receipt)[0]["args"]
    assert ev["id"] == 0 and ev["recordHash"] == H1 and ev["writer"] == chain.accounts[0]
    assert ev["modelId"] == "xgb_shipped_cfg" and ev["verdict"] == "dos" and ev["isThreat"] is True

    r = chain.contract.functions.getRecord(0).call()
    assert (r[0], r[1], r[2], r[3], r[4], r[5], r[7]) == (H1, H2, "xgb_shipped_cfg", "astra_v2", "dos", True, chain.accounts[0])
    assert r[6] == chain.w3.eth.get_block(receipt["blockNumber"])["timestamp"]


def test_ids_are_sequential_and_threat_count_counts_threats_only(chain):
    _log(chain, chain.accounts[0], threat=True)
    _log(chain, chain.accounts[0], rh=b"\x03" * 32, threat=False)
    _log(chain, chain.accounts[0], rh=b"\x04" * 32, threat=True)
    f = chain.contract.functions
    assert f.totalRecords().call() == 3 and f.threatCount().call() == 2


def test_unknown_record_and_empty_hash_are_rejected(chain):
    with pytest.raises(REVERTS, match="does not exist"):
        chain.contract.functions.getRecord(0).call()
    with pytest.raises(REVERTS, match="Empty record hash"):
        _log(chain, chain.accounts[0], rh=Z)


def test_zero_explanation_hash_is_allowed(chain):
    _log(chain, chain.accounts[0], eh=Z)
    assert chain.contract.functions.getRecord(0).call()[1] == Z


def test_there_is_no_function_to_change_or_delete_a_record(chain):
    names = {a.get("name") for a in chain.contract.abi if a["type"] == "function"}
    assert names == {"addWriter", "removeWriter", "logRecord", "getRecord", "isWriter", "owner", "threatCount", "totalRecords"}
