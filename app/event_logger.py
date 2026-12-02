"""
ASTRA — Threat Event Logger

Single entry point used by all prediction routers: one on-chain transaction per
detected threat.
"""

from __future__ import annotations

from typing import Optional

from app.blockchain import blockchain
from app.logger import logger


def record_threat(prediction: dict, extra: Optional[dict] = None) -> Optional[dict]:
    """Log one detected threat. Returns a small reference dict, or None if nothing was logged."""
    tx = blockchain.log_threat(prediction)
    if tx:
        logger.info("Threat '%s' logged on blockchain: %s...", prediction.get("final_verdict"), tx[:20])
        return {"tx_hash": tx}
    return None
