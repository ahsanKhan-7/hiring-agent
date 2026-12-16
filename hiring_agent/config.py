"""Runtime settings, read once from environment variables.

A plain frozen dataclass keeps this dependency free. Every value has a safe default so
`uvicorn hiring_agent.api:app_factory --factory` works with no configuration at all.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    api_key: str = ""
    checkpoint_db: str = "checkpoints.db"
    mcp_server_url: str = ""
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    rate_limit_per_minute: int = 60
    max_body_bytes: int = 2_000_000
    llm_timeout_s: float = 20.0
    llm_max_retries: int = 2
    llm_price_in_per_1k: float = 0.0
    llm_price_out_per_1k: float = 0.0
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            api_key=os.getenv("API_KEY", ""),
            checkpoint_db=os.getenv("CHECKPOINT_DB", "checkpoints.db"),
            mcp_server_url=os.getenv("MCP_SERVER_URL", ""),
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            rate_limit_per_minute=_int("RATE_LIMIT_PER_MINUTE", 60),
            max_body_bytes=_int("MAX_BODY_BYTES", 2_000_000),
            llm_timeout_s=_float("LLM_TIMEOUT_S", 20.0),
            llm_max_retries=_int("LLM_MAX_RETRIES", 2),
            llm_price_in_per_1k=_float("LLM_PRICE_IN_PER_1K", 0.0),
            llm_price_out_per_1k=_float("LLM_PRICE_OUT_PER_1K", 0.0),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )
