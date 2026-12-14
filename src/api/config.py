"""Environment-backed settings for the FallGuard API."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _cors_origins() -> tuple[str, ...]:
    configured = os.environ.get(
        "FALLGUARD_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    return tuple(origin.strip() for origin in configured.split(",") if origin.strip())


@dataclass(frozen=True)
class Settings:
    """Runtime settings that do not contain model or dataset paths."""

    max_upload_bytes: int = int(
        os.environ.get("FALLGUARD_MAX_UPLOAD_BYTES", str(100 * 1024 * 1024))
    )
    cors_origins: tuple[str, ...] = _cors_origins()
    history_limit: int = int(os.environ.get("FALLGUARD_HISTORY_LIMIT", "500"))

    def __post_init__(self) -> None:
        if self.max_upload_bytes < 1:
            raise ValueError("Maximum upload size must be at least one byte.")
        if self.history_limit < 1:
            raise ValueError("History limit must be at least one.")


settings = Settings()
