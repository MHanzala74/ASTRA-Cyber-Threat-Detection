"""
ASTRA - Centralized Configuration
All settings are loaded from environment variables with safe defaults.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List
import os

from dotenv import load_dotenv

# Read ./.env when present (real environment variables win; docker compose passes them in directly).
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)


def _get_env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _get_list(name: str, default: str) -> List[str]:
    raw = os.getenv(name, default)
    return [x.strip() for x in raw.split(",") if x.strip()]


@dataclass(frozen=True)
class Settings:
    # ── App ──────────────────────────────────────────────
    app_name: str        = "ASTRA"
    app_version: str     = "2.0.0"
    app_env: str         = field(default_factory=lambda: _get_env("APP_ENV", "development"))
    api_prefix: str      = "/api/v1"

    # ── Server ───────────────────────────────────────────
    host: str            = field(default_factory=lambda: _get_env("APP_HOST", "0.0.0.0"))
    port: int            = field(default_factory=lambda: int(_get_env("APP_PORT", "8000")))
    workers: int         = field(default_factory=lambda: int(_get_env("APP_WORKERS", "1")))

    # ── Security ─────────────────────────────────────────
    allowed_origins: List[str] = field(
        default_factory=lambda: _get_list(
            "ALLOWED_ORIGINS",
            "http://localhost:3000,http://127.0.0.1:3000"
        )
    )
    rate_limit: int      = field(default_factory=lambda: int(_get_env("RATE_LIMIT_PER_MINUTE", "60")))

    # ── Blockchain ───────────────────────────────────────
    ganache_url: str     = field(default_factory=lambda: _get_env("GANACHE_URL", "http://127.0.0.1:8545"))
    contract_address: str = field(default_factory=lambda: _get_env("CONTRACT_ADDRESS", ""))
    # Account that signs the transactions. It must be unlocked on the node (Ganache/Anvil
    # dev accounts are) and be the contract owner or an authorised writer. Empty = first account.
    writer_address: str  = field(default_factory=lambda: _get_env("WRITER_ADDRESS", ""))

    # ── Audit logging ────────────────────────────────────
    # Detected threats are always logged. Set LOG_BENIGN=true to log benign verdicts too (off by default:
    # one on-chain transaction per logged flow).
    @property
    def log_benign(self) -> bool:
        return _get_env("LOG_BENIGN", "false").strip().lower() in ("1", "true", "yes", "on")

    # ── Models ───────────────────────────────────────────
    default_model: str   = field(default_factory=lambda: _get_env("DEFAULT_MODEL", "xgb_shipped_cfg"))

    # ── Paths ────────────────────────────────────────────
    base_dir: Path       = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    contract_artifact: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "build" / "contracts" / "ThreatLog.json"
    )

    @property
    def models_dir(self) -> Path:
        custom = _get_env("MODELS_DIR", "")
        return Path(custom) if custom else self.base_dir / "models" / "astra_v2"

    @property
    def results_dir(self) -> Path:
        custom = _get_env("RESULTS_DIR", "")
        return Path(custom) if custom else self.base_dir / "results"

    @property
    def journal_path(self) -> Path:
        custom = _get_env("AUDIT_JOURNAL_PATH", "")
        return Path(custom) if custom else self.base_dir / "data" / "audit_journal.jsonl"

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"

    @property
    def log_level(self) -> str:
        return _get_env("LOG_LEVEL", "INFO").upper()

    @property
    def log_file(self) -> str:
        return _get_env("LOG_FILE", "")


settings = Settings()
