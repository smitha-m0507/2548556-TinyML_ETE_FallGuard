"""Sensor upload parsing and INT8 TFLite inference for the Streamlit app."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.preprocess_umafall import resample_recording
from src.umafall_loader import load_umafall_csv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TFLITE_MODEL_PATH = PROJECT_ROOT / "models" / "sensor" / "fallguard_sensor_int8.tflite"
KERAS_MODEL_PATH = PROJECT_ROOT / "models" / "sensor" / "fall_detection_1dcnn.keras"
NORMALIZATION_PATH = PROJECT_ROOT / "dataset" / "processed" / "sensor_umafall" / "normalization.npz"
SENSOR_PREPROCESSING_CONFIG = (
    PROJECT_ROOT / "dataset" / "processed" / "sensor_umafall" / "preprocessing_config.json"
)
SENSOR_EVALUATION_PATH = PROJECT_ROOT / "reports" / "sensor_model_evaluation.json"
SENSOR_QUANTISATION_PATH = PROJECT_ROOT / "reports" / "sensor_quantisation_metrics.json"
RAW_SENSOR_DIRECTORY = (
    PROJECT_ROOT / "dataset" / "raw" / "UMAFall_Dataset_corrected_version"
)
EXPECTED_SENSOR_SHAPE = (3000, 3)
SENSOR_FEATURE_NAMES = ("x_axis", "y_axis", "z_axis")
SENSOR_TYPE_ACCELEROMETER = 0
SENSOR_ID_SMARTPHONE = 0
FALL_THRESHOLD = 0.5


class SensorInferenceError(RuntimeError):
    """A clear, user-facing sensor inference error."""


def _tensorflow():
    import tensorflow as tf

    return tf


def load_sensor_model(model_path: Path = TFLITE_MODEL_PATH) -> tf.lite.Interpreter:
    """Load the INT8 TFLite interpreter and verify its external tensor contract."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Sensor TFLite model not found: {model_path}")

    tf = _tensorflow()
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    if len(input_details) != 1 or len(output_details) != 1:
        raise SensorInferenceError("Sensor model must have one input and one output.")
    if tuple(input_details[0]["shape"]) != (1, *EXPECTED_SENSOR_SHAPE):
        raise SensorInferenceError(
            f"Expected input shape {(1, *EXPECTED_SENSOR_SHAPE)}, "
            f"got {tuple(input_details[0]['shape'])}."
        )
    if np.dtype(input_details[0]["dtype"]) != np.dtype(np.int8):
        raise SensorInferenceError("Sensor model input tensor is not int8.")
    if np.dtype(output_details[0]["dtype"]) != np.dtype(np.int8):
        raise SensorInferenceError("Sensor model output tensor is not int8.")
    return interpreter


def load_training_normalization(
    normalization_path: Path = NORMALIZATION_PATH,
) -> Tuple[np.ndarray, np.ndarray]:
    if not normalization_path.is_file():
        raise FileNotFoundError(
            f"Training-only normalization artifact not found: {normalization_path}"
        )
    with np.load(normalization_path, allow_pickle=False) as normalization:
        mean = normalization["mean"].astype(np.float32)
        standard_deviation = normalization["standard_deviation"].astype(np.float32)
        fitted_on = str(normalization["fitted_on"].item())
    if fitted_on != "train":
        raise SensorInferenceError("Normalization artifact was not fitted on training data.")
    if mean.shape != (3,) or standard_deviation.shape != (3,):
        raise SensorInferenceError("Normalization parameter dimensions are invalid.")
    if not np.isfinite(mean).all() or not np.isfinite(standard_deviation).all():
        raise SensorInferenceError("Normalization parameters contain invalid values.")
    if np.any(standard_deviation <= 0):
        raise SensorInferenceError("Normalization standard deviations must be positive.")
    return mean, standard_deviation


def load_sensor_preprocessing_config() -> Dict[str, object]:
    """Load and verify the preprocessing contract used to build the model."""
    if not SENSOR_PREPROCESSING_CONFIG.is_file():
        raise FileNotFoundError(
            f"Sensor preprocessing configuration not found: "
            f"{SENSOR_PREPROCESSING_CONFIG}"
        )
    try:
        config = json.loads(SENSOR_PREPROCESSING_CONFIG.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SensorInferenceError(
            f"Sensor preprocessing configuration is invalid JSON: {error}"
        ) from error

    if config.get("sensor_type") != SENSOR_TYPE_ACCELEROMETER:
        raise SensorInferenceError("Preprocessing sensor type does not match the model.")
    if config.get("sensor_id") != SENSOR_ID_SMARTPHONE:
        raise SensorInferenceError("Preprocessing sensor ID does not match the model.")
    if tuple(config.get("feature_names", ())) != SENSOR_FEATURE_NAMES:
        raise SensorInferenceError("Preprocessing feature names do not match the model.")
    if config.get("target_timesteps") != EXPECTED_SENSOR_SHAPE[0]:
        raise SensorInferenceError("Preprocessing sequence length does not match the model.")
    if config.get("normalization") != (
        "per-feature standardization fit on training recordings only"
    ):
        raise SensorInferenceError("Preprocessing normalization policy is not recognized.")

    mean, standard_deviation = load_training_normalization()
    configured_mean = np.asarray(config.get("normalization_mean"), dtype=np.float32)
    configured_standard_deviation = np.asarray(
        config.get("normalization_standard_deviation"),
        dtype=np.float32,
    )
    if (
        configured_mean.shape != mean.shape
        or configured_standard_deviation.shape != standard_deviation.shape
        or not np.allclose(configured_mean, mean)
        or not np.allclose(configured_standard_deviation, standard_deviation)
    ):
        raise SensorInferenceError(
            "Normalization parameters do not match the preprocessing configuration."
        )
    return config


def preprocess_sensor_csv(
    csv_path: Path,
    mean: Optional[np.ndarray] = None,
    standard_deviation: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply the exact existing UMAFall sensor preprocessing to one recording."""
    config = load_sensor_preprocessing_config()
    if mean is None or standard_deviation is None:
        mean, standard_deviation = load_training_normalization()

    data = load_umafall_csv(
        csv_path,
        sensor_types=[int(config["sensor_type"])],
        sensor_ids=[int(config["sensor_id"])],
        strict=False,
    )
    required_columns = {"timestamp", *SENSOR_FEATURE_NAMES}
    if not required_columns.issubset(data.columns):
        raise SensorInferenceError("Uploaded CSV does not contain the required sensor columns.")

    timestamps = data["timestamp"].to_numpy(dtype=np.float64)
    values = data.loc[:, list(SENSOR_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    sequence = resample_recording(
        timestamps,
        values,
        target_length=int(config["target_timesteps"]),
    )
    normalized = ((sequence - mean) / standard_deviation).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise SensorInferenceError("Preprocessing produced missing or invalid values.")
    return normalized


def quantize_int8(
    sequence: np.ndarray,
    scale: float,
    zero_point: int,
) -> np.ndarray:
    quantized = np.rint(sequence / scale + zero_point)
    return np.clip(quantized, -128, 127).astype(np.int8)


def run_tflite_inference(
    sequence: np.ndarray,
    interpreter: Optional[tf.lite.Interpreter] = None,
) -> Dict[str, object]:
    if sequence.shape != EXPECTED_SENSOR_SHAPE:
        raise SensorInferenceError(
            f"Sensor sequence must have shape {EXPECTED_SENSOR_SHAPE}; got {sequence.shape}."
        )
    if not np.isfinite(sequence).all():
        raise SensorInferenceError("Sensor sequence contains missing or invalid values.")

    if interpreter is None:
        interpreter = load_sensor_model()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    input_scale, input_zero_point = input_details["quantization"]
    output_scale, output_zero_point = output_details["quantization"]

    quantized_input = quantize_int8(
        sequence,
        float(input_scale),
        int(input_zero_point),
    )
    interpreter.set_tensor(input_details["index"], quantized_input[np.newaxis, ...])
    interpreter.invoke()
    quantized_output = interpreter.get_tensor(output_details["index"])
    quantized_score = quantized_output.reshape(-1)[0]
    probability = float(
        (np.float32(quantized_score) - np.float32(output_zero_point))
        * np.float32(output_scale)
    )
    probability = float(np.clip(probability, 0.0, 1.0))
    predicted_label = "FALL" if probability >= FALL_THRESHOLD else "ADL"
    return {
        "probability_fall": probability,
        "probability_adl": float(1.0 - probability),
        "predicted_label": predicted_label,
        "threshold": FALL_THRESHOLD,
    }


def infer_sensor_csv(csv_path: Path) -> Dict[str, object]:
    sequence = preprocess_sensor_csv(csv_path)
    interpreter = load_sensor_model()
    return run_tflite_inference(sequence, interpreter)


def list_raw_sensor_recordings(limit: Optional[int] = None) -> List[Path]:
    if not RAW_SENSOR_DIRECTORY.is_dir():
        return []
    recordings = sorted(RAW_SENSOR_DIRECTORY.glob("*.csv"))
    if limit is not None:
        recordings = recordings[:limit]
    return recordings


def simulate_recording_windows(
    csv_path: Path,
    window_count: Optional[int] = None,
) -> Tuple[List[Dict[str, object]], np.ndarray]:
    """Infer over growing prefixes of one real recording for replay simulation."""
    if window_count is not None and window_count < 1:
        raise ValueError("window_count must be at least one.")

    config = load_sensor_preprocessing_config()
    data = load_umafall_csv(
        csv_path,
        sensor_types=[int(config["sensor_type"])],
        sensor_ids=[int(config["sensor_id"])],
        strict=False,
    )
    timestamps = data["timestamp"].to_numpy(dtype=np.float64)
    values = data.loc[:, list(SENSOR_FEATURE_NAMES)].to_numpy(dtype=np.float64)
    if len(values) < 300:
        raise SensorInferenceError(
            "Recording is too short for the sequential sensor simulation."
        )

    mean, standard_deviation = load_training_normalization()
    interpreter = load_sensor_model()
    minimum_prefix = min(300, len(values))
    requested_snapshots = window_count or 10
    if requested_snapshots == 1:
        prefix_lengths = np.asarray([len(values)], dtype=np.int64)
    else:
        snapshot_count = min(
            requested_snapshots,
            len(values) - minimum_prefix + 1,
        )
        prefix_lengths = np.unique(
            np.linspace(
                minimum_prefix,
                len(values),
                num=snapshot_count,
                dtype=np.int64,
            )
        )

    history: List[Dict[str, object]] = []
    for window_index, prefix_length in enumerate(prefix_lengths, start=1):
        sequence = resample_recording(
            timestamps[:prefix_length],
            values[:prefix_length],
            target_length=int(config["target_timesteps"]),
        )
        normalized = ((sequence - mean) / standard_deviation).astype(np.float32)
        result = run_tflite_inference(normalized, interpreter)
        result["window"] = window_index
        result["source_rows"] = int(prefix_length)
        result["recording_progress"] = float(prefix_length / len(values))
        history.append(result)
    probabilities = np.asarray(
        [result["probability_fall"] for result in history],
        dtype=np.float32,
    )
    return history, probabilities


def sensor_artifact_status() -> Dict[str, bool]:
    return {
        "tflite_model": TFLITE_MODEL_PATH.is_file(),
        "keras_model": KERAS_MODEL_PATH.is_file(),
        "normalization": NORMALIZATION_PATH.is_file(),
        "preprocessing_config": SENSOR_PREPROCESSING_CONFIG.is_file(),
        "evaluation_report": SENSOR_EVALUATION_PATH.is_file(),
        "quantisation_report": SENSOR_QUANTISATION_PATH.is_file(),
    }


def _describe_model_architecture(model: tf.keras.Model) -> str:
    """Summarize the layers from the saved Keras model configuration."""
    tf = _tensorflow()
    descriptions = []
    for layer in model.layers:
        config = layer.get_config()
        if isinstance(layer, tf.keras.layers.Conv1D):
            descriptions.append(
                f"Conv1D(filters={config['filters']}, "
                f"kernel={config['kernel_size']}, activation={config['activation']})"
            )
        elif isinstance(layer, tf.keras.layers.MaxPooling1D):
            descriptions.append(
                f"MaxPooling1D(pool_size={config['pool_size']})"
            )
        elif isinstance(layer, tf.keras.layers.Dropout):
            descriptions.append(f"Dropout(rate={config['rate']})")
        elif isinstance(layer, tf.keras.layers.GlobalAveragePooling1D):
            descriptions.append("GlobalAveragePooling1D")
        elif isinstance(layer, tf.keras.layers.Dense):
            descriptions.append(
                f"Dense(units={config['units']}, activation={config['activation']})"
            )
    return " -> ".join(descriptions)


def read_sensor_model_info() -> Dict[str, object]:
    evaluation = {}
    quantisation = {}
    if SENSOR_EVALUATION_PATH.is_file():
        evaluation = json.loads(SENSOR_EVALUATION_PATH.read_text(encoding="utf-8"))
    if SENSOR_QUANTISATION_PATH.is_file():
        quantisation = json.loads(SENSOR_QUANTISATION_PATH.read_text(encoding="utf-8"))

    architecture = "Unavailable: saved Keras model artifact not found."
    input_shape = None
    trainable_parameters = None
    keras_model_size = None
    keras_input_shape = None
    tf = None
    if KERAS_MODEL_PATH.is_file():
        tf = _tensorflow()
        model = tf.keras.models.load_model(KERAS_MODEL_PATH, compile=False)
        keras_input_shape = [
            int(dimension) if dimension is not None else None
            for dimension in model.input_shape[1:]
        ]
        trainable_parameters = int(model.count_params())
        architecture = _describe_model_architecture(model)
        keras_model_size = KERAS_MODEL_PATH.stat().st_size

    tflite_input_shape = None
    if TFLITE_MODEL_PATH.is_file():
        if tf is None:
            tf = _tensorflow()
        interpreter = load_sensor_model()
        tflite_input_shape = [
            int(dimension)
            for dimension in interpreter.get_input_details()[0]["shape"][1:]
        ]
    if keras_input_shape is not None and tflite_input_shape is not None:
        if keras_input_shape != tflite_input_shape:
            raise SensorInferenceError(
                "Saved Keras and TensorFlow Lite model input dimensions do not match."
            )
    input_shape = tflite_input_shape or keras_input_shape
    tflite_metrics = quantisation.get("tflite_metrics", evaluation)

    return {
        "input_shape": input_shape,
        "architecture": architecture,
        "trainable_parameters": trainable_parameters,
        "keras_model_size_bytes": keras_model_size,
        "model_size_bytes": (
            TFLITE_MODEL_PATH.stat().st_size if TFLITE_MODEL_PATH.is_file() else None
        ),
        "metrics": {
            "accuracy": tflite_metrics.get("accuracy"),
            "precision": tflite_metrics.get("precision"),
            "recall": tflite_metrics.get(
                "fall_recall",
                tflite_metrics.get("recall"),
            ),
            "f1_score": tflite_metrics.get("f1_score"),
            "specificity": tflite_metrics.get("specificity"),
            "roc_auc": tflite_metrics.get("roc_auc"),
        },
        "confusion_matrix": evaluation.get(
            "confusion_matrix",
            {},
        ),
        "quantisation": quantisation,
    }
