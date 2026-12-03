"""
ASTRA - Blockchain Router
Read the on-chain audit records and verify journal records against the chain.
"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.audit import verify_record
from app.blockchain import RecordNotFound, blockchain

router = APIRouter()


def _require_chain():
    if not blockchain.is_ready():
        raise HTTPException(
            status_code=503,
            detail="Blockchain is not connected. Start a local node, run deploy_contract.py and set CONTRACT_ADDRESS in .env.",
        )


@router.get("/blockchain/status", summary="Blockchain connection status")
def blockchain_status():
    """Whether the node and the ThreatLog contract are reachable, plus owner, writer and record counts."""
    stats = blockchain.get_stats()
    if not stats.get("enabled"):
        return {
            "status": "disabled",
            "message": "ThreatLog contract unavailable (node not running or CONTRACT_ADDRESS missing).",
            "details": stats,
        }
    return {"status": "connected", **stats}


@router.get("/blockchain/logs", summary="List on-chain audit records")
def get_blockchain_logs(
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
):
    """On-chain data only: hashes and labels. The full records are in the journal (see `/blockchain/verify`)."""
    _require_chain()
    return {"total": blockchain.total_records(), "offset": offset, "logs": blockchain.list_records(offset, limit)}


@router.get("/blockchain/logs/{record_id}", summary="Fetch one on-chain record")
def get_single_log(record_id: int):
    _require_chain()
    try:
        return blockchain.get_record(record_id)
    except RecordNotFound:
        raise HTTPException(status_code=404, detail=f"Record {record_id} not found.")


@router.get("/blockchain/verify/{record_id}", summary="Verify a journal record against the chain")
def verify_from_journal(record_id: int):
    """
    Recompute the keccak256 hash of the journal record (and of its explanation) and compare it
    with what is stored on-chain.

    **Proves:** the journal record is unchanged since its hash was written to the chain
    (`status: match`), or that it differs (`status: mismatch`, see `mismatches`).

    **Does not prove:** that the detection was correct, that the input flow was genuine, or that no
    record was deleted. The journal and the chain writer are controlled by the same operator, and the
    chain stores only hashes.
    """
    _require_chain()
    if record_id < 0:
        raise HTTPException(status_code=400, detail="record_id must be a non-negative integer.")
    return verify_record(record_id)


class VerifyRequest(BaseModel):
    record_id: int = Field(..., ge=0)
    record: dict = Field(..., description="The audit record to check, as returned by the journal")
    explanation: Optional[dict] = Field(None, description="Optional explanation to check against the explanation hash")


@router.post("/blockchain/verify", summary="Verify a record you hold against the chain")
def verify_submitted(req: VerifyRequest):
    """
    Same check as the GET endpoint, but for a record you supply. Use it to check a copy of a
    record that you stored elsewhere. The same limits apply: it detects changes to the record
    compared with the hash on-chain; it does not prove the detection was right.
    """
    _require_chain()
    return verify_record(req.record_id, req.record, req.explanation)
