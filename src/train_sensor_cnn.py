"""Train, evaluate, and report the UMAFall 1D CNN experiment."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Dict, Mapping, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

from src.sensor_cnn import build_sensor_cnn


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = PROJECT_ROOT / "dataset" / "processed" / "sensor_umafall"
MODEL_DIRECTORY = PROJECT_ROOT / "models" / "sensor"
REPORT_DIRECTORY = PROJECT_ROOT / "reports"
FIGURE_DIRECTORY = REPORT_DIRECTORY / "figures"
FINAL_MODEL_PATH = MODEL_DIRECTORY / "fall_detection_1dcnn.keras"
CHECKPOINT_PATH = MODEL_DIRECTORY / "checkpoints" / "best.keras"

RANDOM_SEED = 42
MAX_EPOCHS = 60
BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 8
FALL_THRESHOLD = 0.5


def _load_split(name: str) -> Dict[str, np.ndarray]:
    path = DATA_DIRECTORY / f"{name}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Processed {name} dataset not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        split = {
            "X": data["X"].astype(np.float32, copy=False),
            "y": data["y"].astype(np.uint8, copy=False),
            "participant_ids": data["participant_ids"].astype(str),
            "recording_ids": data["recording_ids"].astype(str),
            "feature_names": data["feature_names"].astype(str),
        }

    if split["X"].ndim != 3:
        raise ValueError(f"{name} X must have shape (recordings, time, features).")
    if split["y"].shape != (len(split["X"]),):
        raise ValueError(f"{name} labels do not match the number of recordings.")
    if not np.isfinite(split["X"]).all():
        raise ValueError(f"{name} inputs contain missing or invalid values.")
    if not set(np.unique(split["y"])).issubset({0, 1}):
        raise ValueError(f"{name} labels must be binary values 0 and 1.")
    return split


def _balanced_class_weights(labels: np.ndarray) -> Dict[int, float]:
    class_counts = np.bincount(labels.astype(np.int64), minlength=2)
    if np.any(class_counts == 0):
        raise ValueError("Training data must include both FALL and NON-FALL.")
    sample_count = int(class_counts.sum())
    return {
        class_id: sample_count / (2.0 * int(class_counts[class_id]))
        for class_id in (0, 1)
    }


def _plot_history(history: Mapping[str, list], figure_directory: Path) -> None:
    figure_directory.mkdir(parents=True, exist_ok=True)
    plot_specs = (
        ("accuracy", "Training accuracy", "training_accuracy.png"),
        ("val_accuracy", "Validation accuracy", "validation_accuracy.png"),
        ("loss", "Training loss", "training_loss.png"),
        ("val_loss", "Validation loss", "validation_loss.png"),
    )
    epochs = np.arange(1, len(history["loss"]) + 1)
    for metric_name, title, filename in plot_specs:
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.plot(epochs, history[metric_name], marker="o", markersize=3)
        axis.set(title=title, xlabel="Epoch", ylabel=metric_name.replace("_", " ").title())
        axis.grid(True, alpha=0.3)
        figure.tight_layout()
        figure.savefig(figure_directory / filename, dpi=150)
        plt.close(figure)


def _plot_confusion_matrix(matrix: np.ndarray, figure_directory: Path) -> None:
    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["NON-FALL", "FALL"],
        yticklabels=["NON-FALL", "FALL"],
        xlabel="Predicted label",
        ylabel="True label",
        title="Test confusion matrix",
    )
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                color="black",
            )
    figure.colorbar(image, ax=axis, label="Recording count")
    figure.tight_layout()
    figure.savefig(figure_directory / "confusion_matrix.png", dpi=150)
    plt.close(figure)


def _evaluate(
    model: tf.keras.Model,
    test_data: Mapping[str, np.ndarray],
) -> Dict[str, object]:
    probabilities = model.predict(test_data["X"], batch_size=BATCH_SIZE, verbose=0)
    probabilities = probabilities.reshape(-1)
    predictions = (probabilities >= FALL_THRESHOLD).astype(np.uint8)
    actual = test_data["y"].astype(np.uint8)
    matrix = confusion_matrix(actual, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in matrix.ravel()
    )
    specificity_denominator = true_negative + false_positive
    specificity = (
        true_negative / specificity_denominator
        if specificity_denominator
        else 0.0
    )
    auc = (
        float(roc_auc_score(actual, probabilities))
        if len(np.unique(actual)) == 2
        else None
    )
    false_negative_cases = [
        {
            "recording_id": str(test_data["recording_ids"][index]),
            "participant_id": str(test_data["participant_ids"][index]),
            "fall_probability": float(probabilities[index]),
        }
        for index in np.flatnonzero((actual == 1) & (predictions == 0))
    ]

    metrics: Dict[str, object] = {
        "threshold": FALL_THRESHOLD,
        "test_recordings": int(len(actual)),
        "class_counts": {
            "non_fall": int(np.count_nonzero(actual == 0)),
            "fall": int(np.count_nonzero(actual == 1)),
        },
        "accuracy": float(accuracy_score(actual, predictions)),
        "precision": float(precision_score(actual, predictions, zero_division=0)),
        "recall": float(recall_score(actual, predictions, zero_division=0)),
        "f1_score": float(f1_score(actual, predictions, zero_division=0)),
        "specificity": float(specificity),
        "roc_auc": auc,
        "confusion_matrix": {
            "labels": ["NON-FALL", "FALL"],
            "rows_true_columns_predicted": matrix.tolist(),
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_positive": true_positive,
        },
        "false_negative_cases": false_negative_cases,
    }
    return metrics


def _write_evaluation_report(
    metrics: Mapping[str, object],
    input_shape: Tuple[int, int],
    parameter_count: int,
    model_size_bytes: int,
    history: Mapping[str, list],
) -> None:
    confusion = metrics["confusion_matrix"]
    class_counts = metrics["class_counts"]
    roc_auc = (
        f"{metrics['roc_auc']:.4f}"
        if metrics["roc_auc"] is not None
        else "not available"
    )
    lines = [
        "# Sensor 1D CNN evaluation",
        "",
        "> Research prototype only. This model is not medically validated and",
        "> must not be used as a substitute for emergency or clinical services.",
        "",
        "## Model and experiment",
        "",
        f"- Input shape per recording: `{input_shape}` (time steps, features).",
        "- Input features: smartphone accelerometer x, y, and z axes.",
        "- Target: recording-level FALL vs NON-FALL; timestamp-level fall",
        "  onset/offset annotations are not present in UMAFall.",
        "- Architecture: Conv1D(16, kernel 7) -> MaxPool -> Dropout(0.20) ->",
        "  Conv1D(32, kernel 5) -> MaxPool -> Dropout(0.20) ->",
        "  Conv1D(48, kernel 3) -> GlobalAveragePooling -> Dense(24) ->",
        "  Dropout(0.30) -> Dense(1, sigmoid).",
        f"- Trainable parameters: {parameter_count:,}.",
        f"- Saved Keras model size: {model_size_bytes:,} bytes.",
        f"- Epochs completed: {len(history['loss'])}.",
        f"- Best checkpoint epoch (lowest validation loss): {metrics['best_epoch']}.",
        f"- Training accuracy at best checkpoint: "
        f"{metrics['best_training_accuracy']:.4f}.",
        f"- Validation accuracy at best checkpoint: "
        f"{metrics['best_validation_accuracy']:.4f}.",
        f"- Training loss at best checkpoint: {metrics['best_training_loss']:.4f}.",
        f"- Validation loss at best checkpoint: "
        f"{metrics['best_validation_loss']:.4f}.",
        "- Class weighting: balanced using the training split only.",
        "- Test data was loaded only after training and checkpoint selection.",
        "",
        "## Held-out test results",
        "",
        f"- Recordings: {metrics['test_recordings']}.",
        f"- Class counts: {class_counts['non_fall']} NON-FALL and "
        f"{class_counts['fall']} FALL.",
        f"- Threshold: {metrics['threshold']:.2f}.",
        f"- Accuracy: {metrics['accuracy']:.4f}.",
        f"- Precision: {metrics['precision']:.4f}.",
        f"- FALL recall (sensitivity): {metrics['recall']:.4f}.",
        f"- F1-score: {metrics['f1_score']:.4f}.",
        f"- Specificity: {metrics['specificity']:.4f}.",
        f"- ROC-AUC: {roc_auc}.",
        "",
        "### Confusion matrix",
        "",
        "Rows are true labels and columns are predicted labels; order is",
        "`NON-FALL`, `FALL`.",
        "",
        f"- True negatives: {confusion['true_negative']}",
        f"- False positives: {confusion['false_positive']}",
        f"- False negatives: {confusion['false_negative']}",
        f"- True positives: {confusion['true_positive']}",
        "",
        "### False-negative fall recordings",
        "",
    ]
    false_negatives = metrics["false_negative_cases"]
    if false_negatives:
        lines.extend(
            [
                "| Participant | Recording | Predicted FALL probability |",
                "|---|---|---:|",
            ]
        )
        for case in false_negatives:
            lines.append(
                f"| {case['participant_id']} | `{case['recording_id']}` | "
                f"{case['fall_probability']:.4f} |"
            )
    else:
        lines.append("No false-negative FALL recordings occurred at this threshold.")
    lines.extend(
        [
            "",
            "## Metric interpretation",
            "",
            "- FALL recall measures the fraction of fall recordings detected;",
            "  low recall means more missed falls.",
            "- Specificity measures the fraction of non-fall recordings correctly",
            "  rejected; lower specificity means more false alarms.",
            "- Precision measures how many predicted falls were actual falls.",
            "- F1 balances precision and recall. ROC-AUC measures ranking across",
            "  probability thresholds; it does not select a safe alert threshold.",
            "",
            "## Limitations",
            "",
            "- The evaluation unit is a complete recording, not an event-timed",
            "  short window. No inference about detection latency is supported.",
            "- The test set contains recordings from four held-out participants;",
            "  results may not generalize to other populations or devices.",
            "- Sensor input is dataset-derived and is not live hardware data.",
            "- This experiment is not medical validation.",
            "",
            "## Figures",
            "",
            "- `reports/figures/training_accuracy.png`",
            "- `reports/figures/validation_accuracy.png`",
            "- `reports/figures/training_loss.png`",
            "- `reports/figures/validation_loss.png`",
            "- `reports/figures/confusion_matrix.png`",
            "",
            "Machine-readable history and metrics are saved as",
            "`reports/sensor_training_history.json` and",
            "`reports/sensor_model_evaluation.json`.",
        ]
    )
    REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    (REPORT_DIRECTORY / "sensor_model_evaluation.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def train_and_evaluate() -> Dict[str, object]:
    """Fit on train/validation splits, then evaluate once on the held-out test."""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    tf.config.experimental.enable_op_determinism()

    train_data = _load_split("train")
    validation_data = _load_split("validation")
    if train_data["X"].shape[1:] != validation_data["X"].shape[1:]:
        raise ValueError("Training and validation input dimensions differ.")
    if not np.array_equal(train_data["feature_names"], validation_data["feature_names"]):
        raise ValueError("Training and validation feature orders differ.")

    class_weights = _balanced_class_weights(train_data["y"])
    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    model = build_sensor_cnn(train_data["X"].shape[1:])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            mode="min",
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=CHECKPOINT_PATH,
            monitor="val_loss",
            save_best_only=True,
            mode="min",
        ),
    ]
    history_object = model.fit(
        train_data["X"],
        train_data["y"],
        validation_data=(validation_data["X"], validation_data["y"]),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    model.save(FINAL_MODEL_PATH)
    history = {
        key: [float(value) for value in values]
        for key, values in history_object.history.items()
    }
    (REPORT_DIRECTORY / "sensor_training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    _plot_history(history, FIGURE_DIRECTORY)

    # Keep test loading and evaluation strictly after all training decisions.
    test_data = _load_split("test")
    if test_data["X"].shape[1:] != train_data["X"].shape[1:]:
        raise ValueError("Test input dimensions differ from training dimensions.")
    if not np.array_equal(train_data["feature_names"], test_data["feature_names"]):
        raise ValueError("Training and test feature orders differ.")

    metrics = _evaluate(model, test_data)
    matrix = np.asarray(metrics["confusion_matrix"]["rows_true_columns_predicted"])
    _plot_confusion_matrix(matrix, FIGURE_DIRECTORY)

    metrics["model"] = str(FINAL_MODEL_PATH.relative_to(PROJECT_ROOT))
    metrics["input_shape"] = list(train_data["X"].shape[1:])
    metrics["trainable_parameters"] = int(model.count_params())
    metrics["model_size_bytes"] = int(FINAL_MODEL_PATH.stat().st_size)
    metrics["epochs_completed"] = len(history["loss"])
    best_epoch_index = int(np.argmin(history["val_loss"]))
    metrics["best_epoch"] = best_epoch_index + 1
    metrics["best_training_loss"] = history["loss"][best_epoch_index]
    metrics["best_validation_loss"] = history["val_loss"][best_epoch_index]
    metrics["best_training_accuracy"] = history["accuracy"][best_epoch_index]
    metrics["best_validation_accuracy"] = history["val_accuracy"][best_epoch_index]
    metrics["class_weights"] = {str(key): value for key, value in class_weights.items()}
    metrics["random_seed"] = RANDOM_SEED
    (REPORT_DIRECTORY / "sensor_model_evaluation.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    _write_evaluation_report(
        metrics,
        tuple(train_data["X"].shape[1:]),
        model.count_params(),
        FINAL_MODEL_PATH.stat().st_size,
        history,
    )

    LOGGER.info(
        "Test results: FALL recall=%.4f, false negatives=%d, model size=%d bytes",
        metrics["recall"],
        metrics["confusion_matrix"]["false_negative"],
        FINAL_MODEL_PATH.stat().st_size,
    )
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    result = train_and_evaluate()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
