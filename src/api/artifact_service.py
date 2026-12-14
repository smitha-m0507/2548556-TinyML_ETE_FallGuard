"""Read model metadata and report artifact availability."""

from typing import Any

from src.app.camera_service import camera_artifact_status
from src.app.sensor_service import read_sensor_model_info, sensor_artifact_status


class ArtifactService:
    """Expose artifact-derived status and sensor model information."""

    def status(self) -> dict[str, Any]:
        sensor_artifacts = sensor_artifact_status()
        camera_artifacts = camera_artifact_status()
        return {
            "sensor_ready": all(
                sensor_artifacts[name]
                for name in ("tflite_model", "normalization", "preprocessing_config")
            ),
            "camera_feature_extraction_ready": camera_artifacts["pose_model"],
            "camera_classification_available": False,
            "sensor_artifacts": sensor_artifacts,
            "camera_artifacts": camera_artifacts,
        }

    def sensor_model_info(self) -> dict[str, Any]:
        return read_sensor_model_info()
