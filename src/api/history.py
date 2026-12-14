"""Thread-safe, bounded, process-local sensor prediction history."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Deque


class PredictionHistory:
    """Keep recent sensor predictions in memory for the current API process."""

    def __init__(self, limit: int = 500) -> None:
        if limit < 1:
            raise ValueError("History limit must be at least one.")
        self._entries: Deque[dict[str, Any]] = deque(maxlen=limit)
        self._lock = Lock()

    def add(
        self,
        input_name: str,
        predicted_label: str,
        probability_fall: float,
        probability_adl: float,
        threshold: float,
        source_type: str,
    ) -> dict[str, Any]:
        entry = {
            "input_name": input_name,
            "predicted_label": predicted_label,
            "probability_fall": float(probability_fall),
            "probability_adl": float(probability_adl),
            "threshold": float(threshold),
            "source_type": source_type,
            "created_at": datetime.now(timezone.utc),
        }
        with self._lock:
            self._entries.append(entry)
        return entry.copy()

    def list_recent(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            entries = list(self._entries)
        return [entry.copy() for entry in reversed(entries[-limit:])]

    def clear(self) -> int:
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
        return count

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
