"""Session-only prediction history helpers."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, Iterable, List


def create_history() -> List[Dict[str, object]]:
    return []


def add_history_entry(
    history: List[Dict[str, object]],
    input_name: str,
    predicted_label: str,
    probability_fall: float,
    probability_adl: float,
    source_type: str = "sensor_upload",
) -> List[Dict[str, object]]:
    history.append(
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "source_type": source_type,
            "input": input_name,
            "predicted_label": predicted_label,
            "probability_fall": float(probability_fall),
            "probability_adl": float(probability_adl),
        }
    )
    return history
