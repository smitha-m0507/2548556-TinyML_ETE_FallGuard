"""API adapter for experimental camera pose-feature extraction."""

from pathlib import Path
from typing import Any

import numpy as np


class CameraApiService:
    """Call the existing feature extraction service without classifying video."""

    def analyze_video(self, video_path: Path) -> dict[str, Any]:
        from src.app.camera_service import analyze_uploaded_video

        return analyze_uploaded_video(video_path)

    def analyze_live_frame(self, image_bgr: np.ndarray) -> dict[str, Any]:
        """Run MediaPipe Pose + experimental heuristic on a single live frame."""
        from src.app.camera_service import analyze_live_frame

        return analyze_live_frame(image_bgr)
