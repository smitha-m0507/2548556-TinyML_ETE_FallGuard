"""Convert the trained sensor CNN to strict full-integer TensorFlow Lite."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SENSOR_MODEL_DIRECTORY = PROJECT_ROOT / "models" / "sensor"
DATA_DIRECTORY = PROJECT_ROOT / "dataset" / "processed" / "sensor_umafall"
REPORT_DIRECTORY = PROJECT_ROOT / "reports"

KERAS_MODEL_PATH = SENSOR_MODEL_DIRECTORY / "fall_detection_1dcnn.keras"
BEST_CHECKPOINT_PATH = SENSOR_MODEL_DIRECTORY / "checkpoints" / "best.keras"
TFLITE_MODEL_PATH = SENSOR_MODEL_DIRECTORY / "fallguard_sensor_int8.tflite"
METADATA_PATH = SENSOR_MODEL_DIRECTORY / "fallguard_sensor_int8_metadata.json"
CONFIG_PATH = REPORT_DIRECTORY / "sensor_quantisation_config.json"
METRICS_PATH = REPORT_DIRECTORY / "sensor_quantisation_metrics.json"
REPORT_PATH = REPORT_DIRECTORY / "sensor_quantisation.md"

EXPECTED_INPUT_SHAPE = (3000, 3)
FALL_THRESHOLD = 0.5


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for block in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_training_data() -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    train_path = DATA_DIRECTORY / "train.npz"
    config_path = DATA_DIRECTORY / "preprocessing_config.json"
    normalization_path = DATA_DIRECTORY / "normalization.npz"
    for path in (train_path, config_path, normalization_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required training artifact not found: {path}")

    with np.load(train_path, allow_pickle=False) as data:
        sequences = data["X"].astype(np.float32, copy=False)
        labels = data["y"].astype(np.uint8, copy=False)
        feature_names = data["feature_names"].astype(str)

    preprocessing = json.loads(config_path.read_text(encoding="utf-8"))
    with np.load(normalization_path, allow_pickle=False) as normalization:
        normalization_details = {
            "mean": normalization["mean"].astype(np.float32).tolist(),
            "standard_deviation": normalization["standard_deviation"]
            .astype(np.float32)
            .tolist(),
            "fitted_on": str(normalization["fitted_on"].item()),
        }

    if sequences.ndim != 3 or sequences.shape[1:] != EXPECTED_INPUT_SHAPE:
        raise ValueError(
            f"Training inputs must have shape (samples, {EXPECTED_INPUT_SHAPE}); "
            f"received {sequences.shape}."
        )
    if labels.shape != (len(sequences),):
        raise ValueError("Training labels do not match the number of input sequences.")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Training calibration data must contain both classes.")
    if not np.isfinite(sequences).all():
        raise ValueError("Training calibration data contains non-finite values.")
    if preprocessing.get("label_granularity") != "recording":
        raise ValueError("Unexpected label granularity in preprocessing metadata.")
    if preprocessing.get("normalization", "").find("training") < 0:
        raise ValueError("Preprocessing metadata does not confirm train-only normalization.")
    if normalization_details["fitted_on"] != "train":
        raise ValueError("Normalization parameters were not fitted on training data.")
    if feature_names.tolist() != preprocessing.get("feature_names"):
        raise ValueError("Training feature names differ from preprocessing metadata.")

    return sequences, labels, {
        "preprocessing": preprocessing,
        "normalization": normalization_details,
        "feature_names": feature_names.tolist(),
    }


def _verify_best_checkpoint(model: tf.keras.Model) -> Dict[str, object]:
    if not BEST_CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Best validation checkpoint not found: {BEST_CHECKPOINT_PATH}")

    history_path = REPORT_DIRECTORY / "sensor_training_history.json"
    evaluation_path = REPORT_DIRECTORY / "sensor_model_evaluation.json"
    history = json.loads(history_path.read_text(encoding="utf-8"))
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    best_epoch = int(np.argmin(history["val_loss"]) + 1)
    if evaluation.get("best_epoch") != best_epoch:
        raise ValueError("Evaluation metadata does not identify the best validation epoch.")

    checkpoint = tf.keras.models.load_model(BEST_CHECKPOINT_PATH)
    model_weights = model.get_weights()
    checkpoint_weights = checkpoint.get_weights()
    weights_match = len(model_weights) == len(checkpoint_weights) and all(
        np.array_equal(model_weight, checkpoint_weight)
        for model_weight, checkpoint_weight in zip(model_weights, checkpoint_weights)
    )
    if not weights_match:
        raise ValueError("Saved Keras model differs from its best validation checkpoint.")

    return {
        "best_epoch": best_epoch,
        "best_validation_loss": float(history["val_loss"][best_epoch - 1]),
        "weights_match_best_checkpoint": True,
    }


def _representative_dataset(
    training_sequences: np.ndarray,
    training_labels: np.ndarray,
) -> Iterable[List[np.ndarray]]:
    """Yield every already-normalized training sequence for calibration."""
    class_indices = {
        label: np.flatnonzero(training_labels == label).tolist()
        for label in (0, 1)
    }
    ordered_indices = []
    for position in range(max(len(indices) for indices in class_indices.values())):
        for label in (0, 1):
            if position < len(class_indices[label]):
                ordered_indices.append(class_indices[label][position])

    for index in ordered_indices:
        yield [training_sequences[index : index + 1].astype(np.float32, copy=False)]


def _quantize_input(
    sequence: np.ndarray,
    scale: float,
    zero_point: int,
) -> np.ndarray:
    if scale <= 0:
        raise ValueError("TFLite input quantization scale must be positive.")
    quantized = np.rint(sequence / scale + zero_point)
    return np.clip(quantized, -128, 127).astype(np.int8)


def _dequantize_output(
    quantized_output: np.ndarray,
    scale: float,
    zero_point: int,
) -> np.ndarray:
    if scale <= 0:
        raise ValueError("TFLite output quantization scale must be positive.")
    return (quantized_output.astype(np.float32) - zero_point) * scale


def _tensor_quantization(detail: Mapping[str, object]) -> Dict[str, object]:
    scale, zero_point = detail["quantization"]
    if scale <= 0:
        raise ValueError(
            f"Tensor {detail['name']} has no usable affine quantization parameters."
        )
    return {
        "name": str(detail["name"]),
        "dtype": np.dtype(detail["dtype"]).name,
        "shape": np.asarray(detail["shape"]).tolist(),
        "scale": float(scale),
        "zero_point": int(zero_point),
    }


def _interpreter_details(
    interpreter: tf.lite.Interpreter,
) -> Tuple[Dict[str, object], Dict[str, object], List[str], Dict[str, int]]:
    interpreter.allocate_tensors()
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError("Expected exactly one input and one output tensor.")

    input_detail = inputs[0]
    output_detail = outputs[0]
    if np.dtype(input_detail["dtype"]) != np.dtype(np.int8):
        raise TypeError(f"Expected int8 input tensor, got {input_detail['dtype']}.")
    if np.dtype(output_detail["dtype"]) != np.dtype(np.int8):
        raise TypeError(f"Expected int8 output tensor, got {output_detail['dtype']}.")
    if tuple(input_detail["shape"]) != (1,) + EXPECTED_INPUT_SHAPE:
        raise ValueError(f"Unexpected TFLite input shape: {input_detail['shape']}.")
    if tuple(output_detail["shape"]) != (1, 1):
        raise ValueError(f"Unexpected TFLite output shape: {output_detail['shape']}.")

    tensor_details = interpreter.get_tensor_details()
    float_tensors = [
        {"name": detail["name"], "shape": np.asarray(detail["shape"]).tolist()}
        for detail in tensor_details
        if np.issubdtype(np.dtype(detail["dtype"]), np.floating)
    ]
    if float_tensors:
        raise TypeError(
            "Strict integer conversion retained floating-point tensors: "
            f"{float_tensors}"
        )

    operation_names = sorted(
        {
            str(operation["op_name"])
            for operation in interpreter._get_ops_details()
            if str(operation["op_name"]).upper() != "DELEGATE"
        }
    )
    if any("FLEX" in name.upper() or name.upper() == "CUSTOM" for name in operation_names):
        raise TypeError(f"Non-built-in or Flex operators found: {operation_names}")

    dtype_counts: Dict[str, int] = {}
    for detail in tensor_details:
        dtype_name = np.dtype(detail["dtype"]).name
        dtype_counts[dtype_name] = dtype_counts.get(dtype_name, 0) + 1

    return (
        _tensor_quantization(input_detail),
        _tensor_quantization(output_detail),
        operation_names,
        dtype_counts,
    )


def _run_tflite(
    interpreter: tf.lite.Interpreter,
    sequences: np.ndarray,
    input_detail: Mapping[str, object],
    output_detail: Mapping[str, object],
) -> np.ndarray:
    input_scale, input_zero_point = input_detail["quantization"]
    output_scale, output_zero_point = output_detail["quantization"]
    probabilities = []
    for sequence in sequences:
        quantized_input = _quantize_input(
            sequence[np.newaxis, ...], float(input_scale), int(input_zero_point)
        )
        interpreter.set_tensor(input_detail["index"], quantized_input)
        interpreter.invoke()
        quantized_output = interpreter.get_tensor(output_detail["index"])
        dequantized = _dequantize_output(
            quantized_output, float(output_scale), int(output_zero_point)
        ).reshape(-1)
        if not np.isfinite(dequantized).all():
            raise ValueError("TFLite returned a non-finite dequantized score.")
        if np.any(dequantized < 0.0) or np.any(dequantized > 1.0):
            raise ValueError("TFLite dequantized sigmoid scores are outside [0, 1].")
        probabilities.append(float(dequantized[0]))
    return np.asarray(probabilities, dtype=np.float32)


def _calculate_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
) -> Dict[str, object]:
    predictions = (scores >= FALL_THRESHOLD).astype(np.uint8)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in matrix.ravel()
    )
    auc = (
        float(roc_auc_score(labels, scores))
        if len(np.unique(labels)) == 2
        else None
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "fall_recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1_score": float(f1_score(labels, predictions, zero_division=0)),
        "specificity": (
            true_negative / (true_negative + false_positive)
            if true_negative + false_positive
            else 0.0
        ),
        "roc_auc": auc,
        "confusion_matrix": {
            "labels": ["NON-FALL", "FALL"],
            "rows_true_columns_predicted": matrix.tolist(),
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_positive": true_positive,
        },
    }


def _write_report(
    results: Mapping[str, object],
    quantization_config: Mapping[str, object],
) -> None:
    keras_metrics = results["keras_metrics"]
    tflite_metrics = results["tflite_metrics"]
    differences = results["metric_differences_tflite_minus_keras"]
    keras_matrix = keras_metrics["confusion_matrix"]["rows_true_columns_predicted"]
    tflite_matrix = tflite_metrics["confusion_matrix"]["rows_true_columns_predicted"]
    input_info = quantization_config["input_tensor"]
    output_info = quantization_config["output_tensor"]

    lines = [
        "# Sensor model full-INT8 quantisation",
        "",
        "> This is an offline software conversion and evaluation. No physical",
        "> hardware deployment or medical validation is claimed.",
        "",
        "## What was converted",
        "",
        "- Original model: `models/sensor/fall_detection_1dcnn.keras`.",
        "- Quantized model: `models/sensor/fallguard_sensor_int8.tflite`.",
        f"- Input shape: `{EXPECTED_INPUT_SHAPE}` per sequence; TFLite batch shape",
        "  is `[1, 3000, 3]`.",
        "- Calibration: all 514 genuine training recordings, already processed",
        "  by the same resampling and train-fitted normalization pipeline used",
        "  for model training (374 NON-FALL and 140 FALL).",
        "- Validation and test splits were not used for representative calibration.",
        f"- Best-checkpoint verification: Keras weights exactly match epoch "
        f"{quantization_config['best_checkpoint']['best_epoch']} "
        "with the lowest recorded validation loss.",
        "",
        "## Quantisation overview",
        "",
        "Quantisation represents floating-point values with a smaller integer",
        "range plus a scale and zero point. INT8 weights and activations usually",
        "reduce storage and can improve inference efficiency on supported",
        "processors. Representative calibration runs real training inputs",
        "through the float model to estimate activation ranges; it does not",
        "retrain the network.",
        "",
        "The converter was restricted to `TFLITE_BUILTINS_INT8`, with INT8 input",
        "and output types. It was not allowed to fall back to Select TF Ops or",
        "floating-point operators. Training-time per-axis standardization",
        "remains part of the application input pipeline; the TFLite input scale",
        "and zero point are applied after that normalization.",
        "",
        "## Tensor and operator verification",
        "",
        f"- Input: `{input_info['dtype']}`, shape `{input_info['shape']}`,",
        f"  scale `{input_info['scale']:.10g}`, zero point `{input_info['zero_point']}`.",
        f"- Output: `{output_info['dtype']}`, shape `{output_info['shape']}`,",
        f"  scale `{output_info['scale']:.10g}`, zero point `{output_info['zero_point']}`.",
        f"- Tensor data types: `{quantization_config['tensor_dtype_counts']}`.",
        f"- Built-in operators: `{', '.join(quantization_config['operators'])}`.",
        f"- The 0.5 FALL threshold corresponds to INT8 output code "
        f"`{quantization_config['int8_threshold_code_at_0_5']}`.",
        "- No floating-point tensors remained in the converted interpreter graph.",
        "- Original Keras model SHA-256 was unchanged by conversion.",
        "- Interpreter inference succeeded; dequantized sigmoid scores were finite",
        "  and within [0, 1].",
        "",
        "To use the quantized model, first apply the saved training mean and",
        "standard deviation to raw x/y/z sensor values, then quantize each",
        "normalized value with `round(value / input_scale + input_zero_point)`",
        "and clamp to the INT8 range. Convert the output score using",
        "`(int8_value - output_zero_point) * output_scale`.",
        "",
        "## Test-set comparison",
        "",
        "Both models were evaluated on the same untouched 125-recording test",
        "split at threshold 0.5. The test data was loaded only after the",
        "representative dataset and TFLite model were created.",
        "",
        "| Metric | Keras float32 | TFLite INT8 | Change |",
        "|---|---:|---:|---:|",
    ]
    for metric_name, display_name in (
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("fall_recall", "FALL recall"),
        ("f1_score", "F1-score"),
        ("specificity", "Specificity"),
        ("roc_auc", "ROC-AUC"),
    ):
        keras_value = keras_metrics[metric_name]
        tflite_value = tflite_metrics[metric_name]
        difference = differences[metric_name]
        if keras_value is None or tflite_value is None:
            lines.append(f"| {display_name} | N/A | N/A | N/A |")
        else:
            lines.append(
                f"| {display_name} | {keras_value:.4f} | {tflite_value:.4f} "
                f"| {difference:+.4f} |"
            )
    lines.extend(
        [
            "",
            "### Confusion matrices",
            "",
            "Rows are true labels and columns are predicted labels; order is",
            "`NON-FALL`, `FALL`.",
            "",
            f"- Keras float32: `{keras_matrix}`.",
            f"- TFLite INT8: `{tflite_matrix}`.",
            "",
            "### Model sizes",
            "",
            f"- Keras model: {results['keras_model_size_bytes']:,} bytes.",
            f"- TFLite model: {results['tflite_model_size_bytes']:,} bytes.",
            f"- Size reduction: {results['size_reduction_bytes']:,} bytes "
            f"({results['size_reduction_percent']:.2f}%).",
            "",
            "The same 0.5 threshold was applied after dequantizing the INT8",
            "sigmoid output. Quantized scores have finite resolution, described",
            "by the output scale; scores near 0.5 can therefore move across the",
            "classification threshold. The saved output scale/zero point allow",
            "the corresponding integer threshold to be reproduced.",
            "",
            "## Limitations",
            "",
            "- Model evaluation is trial-level because the source labels do not",
            "  include fall onset/offset times.",
            "- The test set contains recordings from four held-out participants;",
            "  performance may differ on other people, devices, or sensor placement.",
            "- INT8 suitability does not demonstrate latency, power use, or",
            "  successful deployment on a target microcontroller.",
            "- Quantized scores and the threshold require validation on target",
            "  hardware before any real-world use.",
            "- This project is not medically validated.",
            "",
            "Quantization settings and tensor scales are in",
            "`reports/sensor_quantisation_config.json`; model/test metrics are in",
            "`reports/sensor_quantisation_metrics.json`.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def quantize_and_compare() -> Dict[str, object]:
    """Convert strictly to INT8, validate, and compare on the held-out test set."""
    if TFLITE_MODEL_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing quantized model: {TFLITE_MODEL_PATH}"
        )
    for path in (KERAS_MODEL_PATH, BEST_CHECKPOINT_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required trained model artifact not found: {path}")

    original_model_hash = _sha256(KERAS_MODEL_PATH)
    keras_model = tf.keras.models.load_model(KERAS_MODEL_PATH)
    if tuple(keras_model.input_shape[1:]) != EXPECTED_INPUT_SHAPE:
        raise ValueError(
            f"Expected Keras input shape {EXPECTED_INPUT_SHAPE}, "
            f"got {keras_model.input_shape}."
        )
    if tuple(keras_model.output_shape[1:]) != (1,):
        raise ValueError(f"Expected one sigmoid output, got {keras_model.output_shape}.")
    if tf.as_dtype(keras_model.inputs[0].dtype) != tf.float32:
        raise TypeError("The original Keras model input is not float32.")

    checkpoint_verification = _verify_best_checkpoint(keras_model)
    training_sequences, training_labels, preprocessing_details = _load_training_data()
    calibration_class_counts = {
        "non_fall": int(np.count_nonzero(training_labels == 0)),
        "fall": int(np.count_nonzero(training_labels == 1)),
    }

    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: _representative_dataset(
        training_sequences, training_labels
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_model = converter.convert()

    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    input_info, output_info, operators, tensor_dtype_counts = _interpreter_details(
        interpreter
    )
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    # A training example verifies deployment input quantization without touching
    # either validation or test data during calibration/conversion.
    calibration_scores = _run_tflite(
        interpreter,
        training_sequences[:1],
        input_details,
        output_details,
    )
    if not np.isfinite(calibration_scores).all():
        raise ValueError("TFLite smoke inference produced invalid scores.")

    REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    SENSOR_MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    TFLITE_MODEL_PATH.write_bytes(tflite_model)

    # The test set is read only after conversion and its representative-data
    # calibration have completed.
    test_path = DATA_DIRECTORY / "test.npz"
    with np.load(test_path, allow_pickle=False) as test_data:
        test_sequences = test_data["X"].astype(np.float32, copy=False)
        test_labels = test_data["y"].astype(np.uint8, copy=False)
        test_features = test_data["feature_names"].astype(str).tolist()
    if test_sequences.shape[1:] != EXPECTED_INPUT_SHAPE:
        raise ValueError(f"Unexpected test input shape: {test_sequences.shape}.")
    if test_features != preprocessing_details["feature_names"]:
        raise ValueError("Test feature order differs from training feature order.")

    keras_scores = keras_model.predict(test_sequences, verbose=0).reshape(-1)
    tflite_scores = _run_tflite(
        interpreter, test_sequences, input_details, output_details
    )
    keras_metrics = _calculate_metrics(test_labels, keras_scores)
    tflite_metrics = _calculate_metrics(test_labels, tflite_scores)
    metric_names = (
        "accuracy",
        "precision",
        "fall_recall",
        "f1_score",
        "specificity",
        "roc_auc",
    )
    differences = {}
    for name in metric_names:
        if keras_metrics[name] is None or tflite_metrics[name] is None:
            differences[name] = None
            continue
        difference = float(tflite_metrics[name] - keras_metrics[name])
        differences[name] = 0.0 if np.isclose(difference, 0.0, atol=1e-12) else difference

    keras_size = KERAS_MODEL_PATH.stat().st_size
    tflite_size = TFLITE_MODEL_PATH.stat().st_size
    input_scale, input_zero_point = input_details["quantization"]
    output_scale, output_zero_point = output_details["quantization"]
    integer_threshold = int(
        np.ceil(FALL_THRESHOLD / float(output_scale) + int(output_zero_point))
    )
    results: Dict[str, object] = {
        "threshold": FALL_THRESHOLD,
        "test_recordings": int(len(test_labels)),
        "calibration_recordings": int(len(training_sequences)),
        "calibration_class_counts": calibration_class_counts,
        "keras_metrics": keras_metrics,
        "tflite_metrics": tflite_metrics,
        "metric_differences_tflite_minus_keras": differences,
        "keras_model_size_bytes": int(keras_size),
        "tflite_model_size_bytes": int(tflite_size),
        "size_reduction_bytes": int(keras_size - tflite_size),
        "size_reduction_percent": float((keras_size - tflite_size) / keras_size * 100.0),
        "input_shape": [1, *EXPECTED_INPUT_SHAPE],
        "input_dtype": "int8",
        "output_shape": [1, 1],
        "output_dtype": "int8",
        "input_scale": float(input_scale),
        "input_zero_point": int(input_zero_point),
        "output_scale": float(output_scale),
        "output_zero_point": int(output_zero_point),
        "int8_threshold_code_at_0_5": integer_threshold,
        "model_sha256_before_conversion": original_model_hash,
        "model_sha256_after_conversion": _sha256(KERAS_MODEL_PATH),
        "best_checkpoint": checkpoint_verification,
        "operators": operators,
        "tensor_dtype_counts": tensor_dtype_counts,
        "conversion_ops": "TFLITE_BUILTINS_INT8 only",
        "model_path": str(TFLITE_MODEL_PATH.relative_to(PROJECT_ROOT)),
    }
    if results["model_sha256_before_conversion"] != results["model_sha256_after_conversion"]:
        raise RuntimeError("The original Keras model changed during conversion.")

    quantization_config = {
        "converter": "TensorFlow Lite Converter",
        "optimization": "tf.lite.Optimize.DEFAULT",
        "supported_ops": ["TFLITE_BUILTINS_INT8"],
        "inference_input_type": "int8",
        "inference_output_type": "int8",
        "representative_dataset": {
            "source": "dataset/processed/sensor_umafall/train.npz",
            "recordings_used": len(training_sequences),
            "class_counts": calibration_class_counts,
            "preprocessed_inputs_used_without_reprocessing": True,
            "normalization": preprocessing_details["normalization"],
        },
        "input_tensor": input_info,
        "output_tensor": output_info,
        "int8_threshold_code_at_0_5": integer_threshold,
        "operators": operators,
        "tensor_dtype_counts": tensor_dtype_counts,
        "best_checkpoint": checkpoint_verification,
        "keras_sha256": original_model_hash,
        "model_input_shape": list(EXPECTED_INPUT_SHAPE),
        "feature_names": preprocessing_details["feature_names"],
    }

    METADATA_PATH.write_text(
        json.dumps(
            {
                "model_name": "FallGuard sensor fall detector",
                "format": "TensorFlow Lite",
                "quantization": "full integer INT8",
                "input_tensor": input_info,
                "output_tensor": output_info,
                "input_normalization": preprocessing_details["normalization"],
                "feature_names": preprocessing_details["feature_names"],
                "label_mapping": {"0": "NON-FALL", "1": "FALL"},
                "classification_threshold": FALL_THRESHOLD,
                "int8_threshold_code_at_0_5": integer_threshold,
                "calibration_recordings": len(training_sequences),
                "calibration_source": "training split only",
                "test_unit": "whole recording",
                "model_sha256": original_model_hash,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    CONFIG_PATH.write_text(
        json.dumps(quantization_config, indent=2), encoding="utf-8"
    )
    METRICS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    _write_report(results, quantization_config)

    LOGGER.info(
        "INT8 TFLite model saved (%d bytes); FALL recall %.4f",
        tflite_size,
        tflite_metrics["fall_recall"],
    )
    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    result = quantize_and_compare()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
