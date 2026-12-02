"""
ASTRA — Blockchain service (web3)

Talks to the ThreatLog contract on any EVM node (Ganache, Anvil, ...). The chain stores
hashes only; see app/audit.py for how records are built and verified.

Fails gracefully: if the node or the contract is not available, the API still works
and detections are simply not logged.
"""

from __future__ import annotations

import json
from typing import Optional

from web3 import Web3
from web3.exceptions import ContractLogicError

from app.config import settings
from app.hashing import from_hex, to_hex
from app.logger import logger

ZERO_HASH = "0x" + "00" * 32

# A reverted call raises ContractLogicError on a real node (Ganache/Anvil) and TransactionFailed on the
# in-memory eth-tester chain used by the tests; treat both as "the contract said no".
try:
    from eth_tester.exceptions import TransactionFailed
    REVERTS = (ContractLogicError, TransactionFailed)
except ImportError:  # eth-tester is a test-only dependency
    REVERTS = (ContractLogicError,)


class RecordNotFound(Exception):
    """The requested record id does not exist on-chain."""


def load_contract_artifact() -> dict:
    return json.loads(settings.contract_artifact.read_text())


class BlockchainService:
    def __init__(self):
        self._ready = False
        self._w3: Optional[Web3] = None
        self._contract = None
        self._account: Optional[str] = None

    # ── setup ────────────────────────────────────────────────────────
    def connect(self) -> None:
        """Connect using the environment settings (called once at API startup)."""
        if self._ready:
            return
        if not settings.contract_address:
            logger.warning("Blockchain: CONTRACT_ADDRESS not set — audit logging disabled")
            return
        try:
            w3 = Web3(Web3.HTTPProvider(settings.ganache_url))
            if not w3.is_connected():
                logger.warning("Blockchain: cannot connect to %s — audit logging disabled", settings.ganache_url)
                return
            contract = w3.eth.contract(
                address=Web3.to_checksum_address(settings.contract_address),
                abi=load_contract_artifact()["abi"],
            )
            account = Web3.to_checksum_address(settings.writer_address) if settings.writer_address else w3.eth.accounts[0]
            self.attach(w3, contract, account)
        except Exception as e:  # noqa: BLE001 - any failure must leave the API usable
            logger.error("Blockchain init error: %s — audit logging disabled", e)

    def attach(self, w3: Web3, contract, account: str) -> None:
        """Use an existing web3 instance and contract (also used by the tests)."""
        self._w3, self._contract, self._account = w3, contract, account
        self._ready = True
        if not contract.functions.isWriter(account).call():
            logger.warning("Blockchain: account %s is not an authorised writer — writes will fail", account)
        logger.info("Blockchain connected: contract %s, writer %s", contract.address, account)

    def detach(self) -> None:
        self._ready, self._w3, self._contract, self._account = False, None, None, None

    def is_ready(self) -> bool:
        return self._ready

    # ── writing ──────────────────────────────────────────────────────
    def log_record(
        self,
        record_hash: str,
        explanation_hash: Optional[str],
        model_id: str,
        model_version: str,
        verdict: str,
        is_threat: bool,
    ) -> Optional[dict]:
        """Write one record. Returns {record_id, tx_hash, block_number, gas_used} or None on failure."""
        if not self._ready:
            return None
        try:
            tx_hash = self._contract.functions.logRecord(
                from_hex(record_hash),
                from_hex(explanation_hash or ZERO_HASH),
                model_id, model_version, verdict, bool(is_threat),
            ).transact({"from": self._account})
            receipt = self._w3.eth.wait_for_transaction_receipt(tx_hash)
            if receipt["status"] != 1:
                logger.error("Blockchain: transaction %s reverted", to_hex(tx_hash))
                return None
            event = self._contract.events.RecordLogged().process_receipt(receipt)[0]
            return {
                "record_id": int(event["args"]["id"]),
                "tx_hash": to_hex(tx_hash),
                "block_number": receipt["blockNumber"],
                "gas_used": receipt["gasUsed"],
            }
        except REVERTS as e:
            logger.error("Blockchain: contract rejected the record: %s", e)
        except Exception as e:  # noqa: BLE001
            logger.error("Blockchain write error: %s", e)
        return None

    # ── reading ──────────────────────────────────────────────────────
    def get_record(self, record_id: int) -> dict:
        """Read one record from the chain. Raises RecordNotFound for an unknown id."""
        try:
            r = self._contract.functions.getRecord(record_id).call()
        except REVERTS as e:
            raise RecordNotFound(str(e)) from e
        return {
            "record_id": record_id,
            "record_hash": to_hex(r[0]),
            "explanation_hash": to_hex(r[1]),
            "model_id": r[2],
            "model_version": r[3],
            "verdict": r[4],
            "is_threat": r[5],
            "timestamp": r[6],
            "writer": r[7],
        }

    def total_records(self) -> int:
        return int(self._contract.functions.totalRecords().call())

    def list_records(self, offset: int = 0, limit: int = 50) -> list[dict]:
        end = min(self.total_records(), offset + limit)
        return [self.get_record(i) for i in range(offset, end)]

    def get_stats(self) -> dict:
        if not self._ready:
            return {"enabled": False}
        try:
            total = self.total_records()
            threats = int(self._contract.functions.threatCount().call())
            return {
                "enabled": True,
                "contract": self._contract.address,
                "owner": self._contract.functions.owner().call(),
                "writer": self._account,
                "writer_authorised": bool(self._contract.functions.isWriter(self._account).call()),
                "total_records": total,
                "threat_count": threats,
                "benign_count": total - threats,
                "node": settings.ganache_url,
            }
        except Exception as e:  # noqa: BLE001
            logger.error("Blockchain stats error: %s", e)
            return {"enabled": False, "error": str(e)}


blockchain = BlockchainService()
