"""Compose the backend service boundaries used by the API routes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.api.artifact_service import ArtifactService
from src.api.camera_service import CameraApiService
from src.api.sensor_service import SensorApiService


class ApiServices:
    """Stable route-facing facade over independently testable services."""

    def __init__(self) -> None:
        self.sensor = SensorApiService()
        self.camera = CameraApiService()
        self.artifacts = ArtifactService()

    def predict_sensor_csv(self, csv_path: Path) -> dict[str, Any]:
        return self.sensor.predict_csv(csv_path)

    def replay_sensor_csv(
        self,
        csv_path: Path,
        window_count: int,
    ) -> tuple[list[dict[str, Any]], Any]:
        return self.sensor.replay_csv(csv_path, window_count)

    def sensor_model_info(self) -> dict[str, Any]:
        return self.artifacts.sensor_model_info()

    def status(self) -> dict[str, Any]:
        return self.artifacts.status()

    def analyze_camera_video(self, video_path: Path) -> dict[str, Any]:
        return self.camera.analyze_video(video_path)

    def analyze_camera_live_frame(self, image_bgr: np.ndarray) -> dict[str, Any]:
        return self.camera.analyze_live_frame(image_bgr)
