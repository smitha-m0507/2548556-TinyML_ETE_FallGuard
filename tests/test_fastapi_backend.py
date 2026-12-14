import unittest
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from src.api.config import Settings
from src.api.main import create_app
from src.api.services import ApiServices
from src.app.sensor_service import infer_sensor_csv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SENSOR_DIRECTORY = (
    PROJECT_ROOT / "dataset" / "raw" / "UMAFall_Dataset_corrected_version"
)
CAMERA_VIDEO = next(
    iter(sorted((PROJECT_ROOT / "dataset" / "raw" / "videos_ADL").glob("*.mp4"))),
    None,
)


class StubServices(ApiServices):
    def __init__(self) -> None:
        super().__init__()
        self.prediction = {
            "probability_fall": 0.2,
            "probability_adl": 0.8,
            "predicted_label": "ADL",
            "threshold": 0.5,
        }

    def predict_sensor_csv(self, _path: Path) -> dict[str, Any]:
        return self.prediction.copy()

    def replay_sensor_csv(
        self,
        _path: Path,
        window_count: int,
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        entries = [
            {
                "window": index,
                "source_rows": index * 100,
                "recording_progress": index / window_count,
                "predicted_label": "ADL",
                "probability_adl": 0.8,
                "probability_fall": 0.2,
                "threshold": 0.5,
            }
            for index in range(1, window_count + 1)
        ]
        return entries, np.asarray([0.2] * window_count, dtype=np.float32)

    def sensor_model_info(self) -> dict[str, Any]:
        return {
            "input_shape": [3000, 3],
            "architecture": "Conv1D -> GlobalAveragePooling1D -> Dense",
            "trainable_parameters": 8801,
            "keras_model_size_bytes": 159409,
            "model_size_bytes": 20856,
            "metrics": {
                "accuracy": 0.968,
                "precision": 0.90625,
                "recall": 0.9666666666666667,
                "f1_score": 0.9354838709677419,
                "specificity": 0.968421052631579,
                "roc_auc": 0.9915789473684211,
            },
            "confusion_matrix": {
                "labels": ["NON-FALL", "FALL"],
                "rows_true_columns_predicted": [[92, 3], [1, 29]],
            },
            "quantisation": {
                "threshold": 0.5,
                "input_dtype": "int8",
                "output_dtype": "int8",
                "size_reduction_percent": 86.91667346260249,
            },
        }

    def status(self) -> dict[str, Any]:
        return {
            "sensor_ready": True,
            "camera_feature_extraction_ready": True,
            "camera_classification_available": False,
            "sensor_artifacts": {
                "tflite_model": True,
                "keras_model": True,
                "normalization": True,
                "preprocessing_config": True,
                "evaluation_report": True,
                "quantisation_report": True,
            },
            "camera_artifacts": {
                "pose_model": True,
                "feature_report": True,
                "feature_dataset": True,
                "visualizations": True,
            },
        }

    def analyze_camera_video(self, _path: Path) -> dict[str, Any]:
        features = np.zeros((2, 52), dtype=np.float32)
        features[0, 0] = np.nan
        return {
            "sampled_frame_count": 2,
            "pose_detected_frames": 1,
            "pose_detection_rate": 0.5,
            "mean_visible_landmarks": 6.0,
            "mean_landmark_visibility": 0.75,
            "source_fps": 30.0,
            "duration_seconds": 0.1,
            "feature_names": [f"feature_{index}" for index in range(52)],
            "frame_features": features,
        }


class FastApiBackendTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.stub_services = StubServices()
        self.app = create_app(
            Settings(max_upload_bytes=1024, cors_origins=("http://localhost:5173",)),
            services=self.stub_services,
        )
        self.transport = httpx.ASGITransport(app=self.app)
        self.client = httpx.AsyncClient(
            transport=self.transport,
            base_url="http://testserver",
        )

    async def asyncTearDown(self) -> None:
        await self.client.aclose()

    async def test_health_and_openapi_startup(self) -> None:
        health = await self.client.get("/health")
        openapi = await self.client.get("/openapi.json")

        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")
        self.assertEqual(openapi.status_code, 200)
        self.assertIn("/api/v1/sensor/predict", openapi.json()["paths"])

    async def test_status_endpoint_reports_components_without_paths(self) -> None:
        response = await self.client.get("/api/v1/status")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["sensor_ready"])
        self.assertFalse(response.json()["camera_classification_available"])
        self.assertNotIn("models/", response.text)

    async def test_sensor_upload_prediction_and_history(self) -> None:
        response = await self.client.post(
            "/api/v1/sensor/predict",
            files={"file": ("sample.csv", b"sample", "text/csv")},
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["predicted_label"], "ADL")
        self.assertAlmostEqual(payload["probability_adl"] + payload["probability_fall"], 1.0)
        self.assertEqual(payload["source_type"], "sensor_upload")
        self.assertTrue(payload["created_at"].endswith("Z"))

        history = await self.client.get("/api/v1/history")
        self.assertEqual(history.status_code, 200)
        self.assertEqual(history.json()["count"], 1)
        self.assertEqual(history.json()["entries"][0]["input_name"], "sample.csv")

    async def test_invalid_upload_type_and_size_are_rejected(self) -> None:
        unsupported = await self.client.post(
            "/api/v1/sensor/predict",
            files={"file": ("sample.txt", b"sample", "text/plain")},
        )
        oversized_app = create_app(
            Settings(max_upload_bytes=3),
            services=self.stub_services,
        )
        oversized_transport = httpx.ASGITransport(app=oversized_app)
        async with httpx.AsyncClient(
            transport=oversized_transport,
            base_url="http://testserver",
        ) as oversized_client:
            oversized = await oversized_client.post(
                "/api/v1/sensor/predict",
                files={"file": ("sample.csv", b"1234", "text/csv")},
            )

        self.assertEqual(unsupported.status_code, 415)
        self.assertEqual(oversized.status_code, 413)

    async def test_sensor_bad_recording_and_missing_artifact_errors(self) -> None:
        invalid_app = create_app(services=ApiServices())
        invalid_transport = httpx.ASGITransport(app=invalid_app)
        async with httpx.AsyncClient(
            transport=invalid_transport,
            base_url="http://testserver",
        ) as invalid_client:
            invalid = await invalid_client.post(
                "/api/v1/sensor/predict",
                files={"file": ("broken.csv", b"not;a;umafall;recording", "text/csv")},
            )
        self.assertEqual(invalid.status_code, 422)

        self.stub_services.predict_sensor_csv = lambda _path: (_ for _ in ()).throw(
            FileNotFoundError("sensitive local path")
        )
        missing = await self.client.post(
            "/api/v1/sensor/predict",
            files={"file": ("sample.csv", b"sample", "text/csv")},
        )
        self.assertEqual(missing.status_code, 503)
        self.assertNotIn("sensitive local path", missing.text)
        self.assertNotIn(str(PROJECT_ROOT), missing.text)

    async def test_sensor_replay_response_and_history(self) -> None:
        response = await self.client.post(
            "/api/v1/sensor/replay?windows=3",
            files={"file": ("sample.csv", b"sample", "text/csv")},
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(len(payload["predictions"]), 3)
        self.assertEqual(payload["predictions"][-1]["recording_progress"], 1.0)
        self.assertIn("exploratory", payload["note"])
        history = await self.client.get("/api/v1/history")
        self.assertEqual(history.json()["entries"][0]["source_type"], "sensor_replay")

    async def test_model_information_response_uses_validated_schema(self) -> None:
        response = await self.client.get("/api/v1/models/sensor")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["input_shape"], [3000, 3])
        self.assertEqual(payload["input_dtype"], "int8")
        self.assertAlmostEqual(payload["metrics"]["accuracy"], 0.968)
        self.assertNotIn("model_path", response.text)

    async def test_camera_analysis_is_features_only_and_json_safe(self) -> None:
        response = await self.client.post(
            "/api/v1/camera/analyze",
            files={"file": ("sample.mp4", b"video", "video/mp4")},
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertFalse(payload["classification_available"])
        self.assertEqual(payload["label"], "UNLABELED")
        self.assertEqual(payload["sampled_frame_count"], 2)
        self.assertIsNone(payload["frame_features"][0][0])

    async def test_camera_sample_catalog_and_video_route(self) -> None:
        response = await self.client.get("/api/v1/camera/samples")

        self.assertEqual(response.status_code, 200)
        samples = response.json()
        self.assertEqual(len(samples), 11)
        self.assertEqual({sample["category"] for sample in samples}, {"ADL", "FALL"})
        self.assertTrue(all("dataset" not in sample["video_url"] for sample in samples))

        sample_video = await self.client.get(samples[0]["video_url"])
        self.assertEqual(sample_video.status_code, 200)
        self.assertTrue(sample_video.headers["content-type"].startswith("video/"))
        self.assertGreater(len(sample_video.content), 0)

        missing_video = await self.client.get("/api/v1/camera/samples/not-a-sample/video")
        self.assertEqual(missing_video.status_code, 404)

    async def test_camera_processing_error_and_bad_extension(self) -> None:
        unsupported = await self.client.post(
            "/api/v1/camera/analyze",
            files={"file": ("sample.csv", b"video", "text/csv")},
        )
        self.stub_services.analyze_camera_video = lambda _path: (_ for _ in ()).throw(
            ValueError("decode failure with private path")
        )
        invalid_video = await self.client.post(
            "/api/v1/camera/analyze",
            files={"file": ("sample.mp4", b"video", "video/mp4")},
        )

        self.assertEqual(unsupported.status_code, 415)
        self.assertEqual(invalid_video.status_code, 422)
        self.assertNotIn("private path", invalid_video.text)

    async def test_history_can_be_cleared(self) -> None:
        await self.client.post(
            "/api/v1/sensor/predict",
            files={"file": ("sample.csv", b"sample", "text/csv")},
        )
        cleared = await self.client.delete("/api/v1/history")
        empty = await self.client.get("/api/v1/history")

        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(cleared.json()["deleted_count"], 1)
        self.assertEqual(empty.json()["count"], 0)

    async def test_cors_allows_configured_frontend_origin(self) -> None:
        response = await self.client.options(
            "/api/v1/status",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers["access-control-allow-origin"],
            "http://localhost:5173",
        )


class ExistingSensorParityTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_sensor_upload_matches_existing_inference(self) -> None:
        recordings = sorted(SENSOR_DIRECTORY.glob("*.csv"))
        if not recordings:
            self.fail("No real UMAFall CSV is available for inference parity testing.")
        recording = recordings[0]
        expected = infer_sensor_csv(recording)

        app = create_app(services=ApiServices())
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.post(
                "/api/v1/sensor/predict",
                files={
                    "file": (
                        recording.name,
                        recording.read_bytes(),
                        "text/csv",
                    )
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        actual = response.json()
        self.assertEqual(actual["predicted_label"], expected["predicted_label"])
        self.assertEqual(actual["threshold"], expected["threshold"])
        self.assertEqual(actual["probability_fall"], expected["probability_fall"])
        self.assertEqual(actual["probability_adl"], expected["probability_adl"])

    async def test_real_model_information_endpoint_uses_existing_artifacts(self) -> None:
        app = create_app(services=ApiServices())
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.get("/api/v1/models/sensor")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["input_shape"], [3000, 3])
        self.assertEqual(response.json()["trainable_parameters"], 8801)

    async def test_real_camera_video_returns_features_without_classification(self) -> None:
        if CAMERA_VIDEO is None:
            self.skipTest("No real ADL MP4 is available for camera API validation.")
        if not (PROJECT_ROOT / "models" / "camera" / "pose_landmarker_lite.task").is_file():
            self.skipTest("MediaPipe Pose model artifact is not available.")

        app = create_app(services=ApiServices())
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            response = await client.post(
                "/api/v1/camera/analyze",
                files={
                    "file": (
                        CAMERA_VIDEO.name,
                        CAMERA_VIDEO.read_bytes(),
                        "video/mp4",
                    )
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertFalse(payload["classification_available"])
        self.assertEqual(payload["label"], "UNLABELED")
        self.assertGreater(payload["sampled_frame_count"], 0)
        self.assertEqual(len(payload["feature_names"]), 52)
        self.assertLessEqual(payload["frames_returned"], 300)


if __name__ == "__main__":
    unittest.main()
