import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.app.camera_service import camera_artifact_status, analyze_uploaded_video
from src.app.history import add_history_entry, create_history
from src.app.sensor_service import (
    SensorInferenceError,
    infer_sensor_csv,
    load_sensor_model,
    preprocess_sensor_csv,
    read_sensor_model_info,
    run_tflite_inference,
    simulate_recording_windows,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_SENSOR_DIRECTORY = (
    PROJECT_ROOT / "dataset" / "raw" / "UMAFall_Dataset_corrected_version"
)
TFLITE_MODEL_PATH = (
    PROJECT_ROOT / "models" / "sensor" / "fallguard_sensor_int8.tflite"
)


class StreamlitSensorServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        files = sorted(RAW_SENSOR_DIRECTORY.glob("*.csv"))
        if not files:
            raise FileNotFoundError("No corrected UMAFall CSV files found.")
        self.valid_csv = files[0]

    def test_model_loading_and_tensor_contract(self) -> None:
        interpreter = load_sensor_model(TFLITE_MODEL_PATH)
        input_details = interpreter.get_input_details()[0]
        output_details = interpreter.get_output_details()[0]

        self.assertEqual(tuple(input_details["shape"]), (1, 3000, 3))
        self.assertEqual(input_details["dtype"], np.int8)
        self.assertEqual(tuple(output_details["shape"]), (1, 1))
        self.assertEqual(output_details["dtype"], np.int8)

    def test_valid_sensor_csv_preprocessing_and_prediction(self) -> None:
        sequence = preprocess_sensor_csv(self.valid_csv)
        result = infer_sensor_csv(self.valid_csv)

        self.assertEqual(sequence.shape, (3000, 3))
        self.assertTrue(np.isfinite(sequence).all())
        self.assertIn(result["predicted_label"], {"ADL", "FALL"})
        self.assertGreaterEqual(result["probability_fall"], 0.0)
        self.assertLessEqual(result["probability_fall"], 1.0)

    def test_invalid_sensor_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            invalid_path = Path(directory) / "invalid.csv"
            invalid_path.write_text(
                "% Name: invalid\n"
                "not;a;valid;sensor;row\n",
                encoding="utf-8",
            )
            with self.assertRaises((SensorInferenceError, ValueError)):
                preprocess_sensor_csv(invalid_path)

    def test_missing_model_artifact_is_reported(self) -> None:
        missing_path = PROJECT_ROOT / "models" / "sensor" / "missing.tflite"
        with self.assertRaises(FileNotFoundError):
            load_sensor_model(missing_path)

    def test_preprocessed_sequence_prediction_shape(self) -> None:
        sequence = preprocess_sensor_csv(self.valid_csv)
        interpreter = load_sensor_model(TFLITE_MODEL_PATH)
        result = run_tflite_inference(sequence, interpreter)

        self.assertEqual(result["predicted_label"] in {"ADL", "FALL"}, True)
        self.assertAlmostEqual(
            result["probability_adl"] + result["probability_fall"],
            1.0,
            places=6,
        )

    def test_inference_rejects_an_incorrect_input_shape(self) -> None:
        with self.assertRaises(SensorInferenceError):
            run_tflite_inference(np.zeros((300, 3), dtype=np.float32))

    def test_preprocessing_matches_saved_training_sequence(self) -> None:
        train_path = PROJECT_ROOT / "dataset" / "processed" / "sensor_umafall" / "train.npz"
        with np.load(train_path, allow_pickle=False) as training:
            recording_id = str(training["recording_ids"][0])
            expected_sequence = training["X"][0]

        recording_path = RAW_SENSOR_DIRECTORY / f"{recording_id}.csv"
        actual_sequence = preprocess_sensor_csv(recording_path)
        np.testing.assert_allclose(actual_sequence, expected_sequence, rtol=1e-5, atol=1e-5)

    def test_replay_resamples_growing_real_prefixes_to_model_shape(self) -> None:
        captured_sequences = []

        def capture_inference(sequence, _interpreter):
            captured_sequences.append(sequence.copy())
            return {
                "predicted_label": "ADL",
                "probability_fall": 0.1,
                "probability_adl": 0.9,
                "threshold": 0.5,
            }

        with patch("src.app.sensor_service.load_sensor_model", return_value=object()), patch(
            "src.app.sensor_service.run_tflite_inference",
            side_effect=capture_inference,
        ):
            history, probabilities = simulate_recording_windows(
                self.valid_csv,
                window_count=3,
            )

        self.assertEqual(len(history), 3)
        self.assertEqual(probabilities.shape, (3,))
        self.assertTrue(all(sequence.shape == (3000, 3) for sequence in captured_sequences))
        self.assertTrue(all(np.isfinite(sequence).all() for sequence in captured_sequences))
        source_rows = [entry["source_rows"] for entry in history]
        self.assertEqual(source_rows, sorted(source_rows))
        self.assertEqual(history[-1]["recording_progress"], 1.0)

    def test_single_replay_snapshot_uses_the_complete_recording(self) -> None:
        with patch("src.app.sensor_service.load_sensor_model", return_value=object()), patch(
            "src.app.sensor_service.run_tflite_inference",
            return_value={
                "predicted_label": "ADL",
                "probability_fall": 0.1,
                "probability_adl": 0.9,
                "threshold": 0.5,
            },
        ):
            history, _ = simulate_recording_windows(self.valid_csv, window_count=1)

        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["recording_progress"], 1.0)

    def test_model_information_comes_from_saved_model_artifacts(self) -> None:
        info = read_sensor_model_info()

        self.assertEqual(info["input_shape"], [3000, 3])
        self.assertTrue(all(type(dimension) is int for dimension in info["input_shape"]))
        self.assertEqual(info["trainable_parameters"], 8801)
        self.assertIn("Conv1D(filters=16", info["architecture"])
        self.assertGreater(info["model_size_bytes"], 0)
        self.assertAlmostEqual(info["metrics"]["accuracy"], 0.968)


class StreamlitHistoryAndCameraTests(unittest.TestCase):
    def test_history_is_session_entry_format(self) -> None:
        history = create_history()
        history = add_history_entry(
            history,
            "sample.csv",
            "FALL",
            0.82,
            0.18,
        )

        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["input"], "sample.csv")
        self.assertEqual(history[0]["predicted_label"], "FALL")
        self.assertIn("timestamp", history[0])

    def test_camera_status_reads_existing_artifacts(self) -> None:
        status = camera_artifact_status()

        self.assertTrue(status["pose_model"])
        self.assertTrue(status["feature_report"])
        self.assertTrue(status["feature_dataset"])

    def test_camera_missing_video_is_reported(self) -> None:
        missing_path = PROJECT_ROOT / "dataset" / "raw" / "missing.mp4"
        with self.assertRaises(FileNotFoundError):
            analyze_uploaded_video(missing_path)


class StreamlitStartupTests(unittest.TestCase):
    def test_app_starts_and_shows_home(self) -> None:
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError as error:
            self.fail(f"Streamlit AppTest unavailable: {error}")

        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
        app.run(timeout=30)

        self.assertEqual(app.exception, [])
        titles = [element.value for element in app.get("title")]
        markdown = [element.value for element in app.get("markdown")]
        page_text = " ".join(titles + markdown)
        self.assertIn("FallGuard", page_text)

    def test_every_dashboard_section_renders_without_streamlit_errors(self) -> None:
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
        app.run(timeout=120)
        for page in (
            "Home",
            "Sensor-Based Detection",
            "Live Sensor Simulation",
            "Camera Analysis",
            "Model Information",
            "Prediction History",
        ):
            app.sidebar.radio[0].set_value(page)
            app.run(timeout=120)
            self.assertEqual(app.exception, [], f"Streamlit page failed: {page}")
