"""
ASTRA — Audit records: build, store, verify

For every detected threat ASTRA keeps the full audit record in an append-only local
journal (data/audit_journal.jsonl) and writes only its keccak256 hash (plus the
explanation hash and a few labels) to the ThreatLog contract.

    journal entry = {record_id, tx_hash, record, explanation}
    chain record  = {record_hash, explanation_hash, model_id, model_version, verdict, ...}

verify_record() recomputes the hashes from the journal entry and compares them with the
chain.

Every logged detection carries its explanation (TreeSHAP) when the model supports one; for
models that cannot be explained the record says "not_explainable" and the on-chain
explanationHash is zero.

WHAT THIS PROVES: a record in the journal (or one you submit) is byte-for-byte the record
whose hash was written to the chain, i.e. it was not edited afterwards.
WHAT IT DOES NOT PROVE: that the original detection was correct, that the input flow was
genuine, or that the record was never deleted; the journal and the chain writer are
controlled by the same operator, so an operator who controls both could write false
records in the first place. The chain stores only hashes.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.blockchain import RecordNotFound, ZERO_HASH, blockchain
from app.config import settings
from app.explain import explanation_hash
from app.hashing import keccak_hex
from app.logger import logger

RECORD_VERSION = 1
MODEL_VERSION = "astra_v2"


# ── record ───────────────────────────────────────────────────────────
def build_record(
    *,
    model_id: str,
    verdict: str,
    severity: str,
    is_threat: bool,
    confidence: Optional[float],
    recommended_action: str,
    flow_features: dict,
    explanation: Optional[dict] = None,
    explanation_status: Optional[str] = None,
) -> dict:
    """
    The audit record that gets hashed. `flow_hash` links it to the input flow without storing it.

    explanation_status says plainly what the record contains: "included" (explanation_hash is set and the
    explanation is in the journal), "not_explainable" (the model has no explanation method; hash is null
    and the on-chain explanationHash is zero) or "failed" (explanation raised an error; same, no fake one).
    """
    if explanation_status is None:
        explanation_status = "included" if explanation else "not_explainable"
    return {
        "record_version": RECORD_VERSION,
        "model_id": model_id,
        "model_version": MODEL_VERSION,
        "verdict": verdict,
        "severity": severity,
        "is_threat": is_threat,
        "confidence": None if confidence is None else round(float(confidence), 4),
        "recommended_action": recommended_action,
        "explanation_status": explanation_status,
        "explanation_hash": explanation["explanation_hash"] if explanation else None,
        "flow_hash": keccak_hex({k: round(float(v), 6) for k, v in flow_features.items()}),
        "logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# ── journal ──────────────────────────────────────────────────────────
class AuditJournal:
    """Append-only JSON-lines file; one entry per on-chain record."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, entry: dict) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")

    def get(self, record_id: int) -> Optional[dict]:
        if not self.path.exists():
            return None
        with self._lock, self.path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    if entry.get("record_id") == record_id:
                        return entry
        return None


def _journal() -> AuditJournal:
    return AuditJournal(settings.journal_path)


# ── write path ───────────────────────────────────────────────────────
def log_detection(record: dict, explanation: Optional[dict] = None) -> Optional[dict]:
    """
    Write `record` to the chain and the journal. Returns {record_id, tx_hash, record_hash},
    or None when the chain is unavailable or the write failed (the detection itself is unaffected).
    """
    if not blockchain.is_ready():
        return None
    record_hash = keccak_hex(record)
    tx = blockchain.log_record(
        record_hash, record["explanation_hash"], record["model_id"], record["model_version"],
        record["verdict"], record["is_threat"],
    )
    if tx is None:
        return None
    try:
        _journal().append({"record_id": tx["record_id"], "tx_hash": tx["tx_hash"],
                           "record": record, "explanation": explanation})
    except OSError as e:  # the record is on-chain but cannot be verified later
        logger.error("Audit journal write failed for record %s: %s", tx["record_id"], e)
    logger.info("Audit record %s logged (%s, %s)", tx["record_id"], record["model_id"], record["verdict"])
    return {"record_id": tx["record_id"], "tx_hash": tx["tx_hash"], "record_hash": record_hash}


# ── verify path ──────────────────────────────────────────────────────
def verify_record(record_id: int, record: Optional[dict] = None, explanation: Optional[dict] = None) -> dict:
    """
    Compare a record with what is stored on-chain for `record_id`.

    If `record` is None the journal entry is used. Result `status`:
        match           every check passed
        mismatch        the record (or explanation) differs from the chain; see `mismatches`
        not_on_chain    no such record id on the chain
        not_in_journal  the chain has the record but the journal does not
    """
    try:
        onchain = blockchain.get_record(record_id)
    except RecordNotFound:
        return {"record_id": record_id, "status": "not_on_chain", "onchain": None, "mismatches": []}

    source = "submitted"
    if record is None:
        entry = _journal().get(record_id)
        if entry is None:
            return {"record_id": record_id, "status": "not_in_journal", "onchain": onchain, "mismatches": []}
        record, explanation, source = entry["record"], entry.get("explanation"), "journal"

    mismatches = []
    computed = keccak_hex(record)
    if computed != onchain["record_hash"]:
        mismatches.append("record_hash")
    for field in ("model_id", "model_version", "verdict", "is_threat"):
        if record.get(field) != onchain[field]:
            mismatches.append(field)
    if (record.get("explanation_hash") or ZERO_HASH) != onchain["explanation_hash"]:
        mismatches.append("explanation_hash")
    if explanation is not None and explanation_hash(explanation) != onchain["explanation_hash"]:
        mismatches.append("explanation")
    if source == "journal" and record.get("explanation_status") == "included" and explanation is None:
        mismatches.append("explanation_missing")   # the record says an explanation exists but it was removed

    return {
        "record_id": record_id,
        "status": "match" if not mismatches else "mismatch",
        "source": source,
        "computed_record_hash": computed,
        "explanation_checked": explanation is not None,
        "onchain": onchain,
        "mismatches": mismatches,
    }
