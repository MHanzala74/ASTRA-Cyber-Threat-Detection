"""
ASTRA - Hashing helpers

One deterministic serialisation and one hash function (keccak256, the hash used by
Ethereum) for everything that is committed to the chain: audit records and
explanations.
"""

from __future__ import annotations

import json

from eth_utils import keccak


def canonical_json(obj: dict) -> bytes:
    """Deterministic serialisation so the same object always hashes the same."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def to_hex(b: bytes) -> str:
    return "0x" + b.hex()


def from_hex(h: str) -> bytes:
    return bytes.fromhex(h[2:] if h.startswith("0x") else h)


def keccak_hex(obj: dict) -> str:
    """keccak256 of the canonical JSON of `obj`, as a 0x-prefixed hex string."""
    return to_hex(keccak(canonical_json(obj)))
