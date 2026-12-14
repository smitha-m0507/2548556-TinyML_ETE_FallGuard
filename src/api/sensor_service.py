"""API adapter for the existing sensor preprocessing and INT8 inference."""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Any

from src.app.sensor_service import (
    load_sensor_model,
    preprocess_sensor_csv,
    run_tflite_inference,
    simulate_recording_windows,
)


class SensorApiService:
    """Own lazy loading and serialized use of the shared TFLite interpreter."""

    def __init__(self) -> None:
        self._interpreter: Any = None
        self._interpreter_lock = Lock()

    def predict_csv(self, csv_path: Path) -> dict[str, Any]:
        sequence = preprocess_sensor_csv(csv_path)
        with self._interpreter_lock:
            if self._interpreter is None:
                self._interpreter = load_sensor_model()
            return run_tflite_inference(sequence, self._interpreter)

    def replay_csv(
        self,
        csv_path: Path,
        window_count: int,
    ) -> tuple[list[dict[str, Any]], Any]:
        return simulate_recording_windows(csv_path, window_count=window_count)
