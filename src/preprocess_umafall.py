"""Create participant-disjoint, fixed-length UMAFall sensor sequences."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from src.umafall_loader import load_umafall_csv, read_umafall_metadata


LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRECTORY = (
    PROJECT_ROOT
    / "dataset"
    / "raw"
    / "UMAFall_Dataset_corrected_version"
)
OUTPUT_DIRECTORY = PROJECT_ROOT / "dataset" / "processed" / "sensor_umafall"

SENSOR_TYPE_ACCELEROMETER = 0
SENSOR_ID_SMARTPHONE = 0
FEATURE_NAMES = ("x_axis", "y_axis", "z_axis")

# The inspected smartphone accelerometer recordings contain about 3,000 samples
# over roughly 15,000 timestamp units, so this preserves their observed scale.
FIXED_TIMESTEPS = 3000
RANDOM_SEED = 0
VALIDATION_SEED = 100


def resample_recording(
    timestamps: np.ndarray,
    values: np.ndarray,
    target_length: int = FIXED_TIMESTEPS,
) -> np.ndarray:
    """Interpolate one three-axis recording to a fixed number of time steps."""
    timestamps = np.asarray(timestamps, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)

    if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
        raise ValueError("Sensor values must have shape (samples, 3).")
    if len(timestamps) != len(values):
        raise ValueError("Timestamp and sensor-value lengths must match.")
    if target_length < 2:
        raise ValueError("target_length must be at least 2.")
    if len(timestamps) < 2:
        raise ValueError("At least two sensor samples are required.")
    if not np.isfinite(timestamps).all() or not np.isfinite(values).all():
        raise ValueError("Timestamps and sensor values must all be finite.")

    order = np.argsort(timestamps, kind="stable")
    timestamps = timestamps[order]
    values = values[order]

    unique_timestamps, inverse = np.unique(timestamps, return_inverse=True)
    if len(unique_timestamps) < 2:
        raise ValueError("At least two unique timestamp values are required.")

    summed_values = np.zeros((len(unique_timestamps), len(FEATURE_NAMES)))
    np.add.at(summed_values, inverse, values)
    sample_counts = np.bincount(inverse)
    averaged_values = summed_values / sample_counts[:, None]

    target_timestamps = np.linspace(
        unique_timestamps[0], unique_timestamps[-1], target_length
    )
    sequence = np.column_stack(
        [
            np.interp(target_timestamps, unique_timestamps, averaged_values[:, axis])
            for axis in range(len(FEATURE_NAMES))
        ]
    )
    return sequence.astype(np.float32)


def split_by_participant(
    participant_ids: Sequence[str],
    labels: Sequence[int],
    seed: int = RANDOM_SEED,
    validation_seed: int = VALIDATION_SEED,
) -> Dict[str, np.ndarray]:
    """Split recording indices by participant, stratifying on fall participation."""
    if len(participant_ids) != len(labels):
        raise ValueError("participant_ids and labels must have equal lengths.")

    indices_by_participant: Dict[str, List[int]] = defaultdict(list)
    for index, participant_id in enumerate(participant_ids):
        indices_by_participant[str(participant_id)].append(index)

    participants = np.array(sorted(indices_by_participant))
    if len(participants) < 3:
        raise ValueError("At least three participants are required for three splits.")

    labels_array = np.asarray(labels, dtype=np.int64)
    participant_has_fall = np.array(
        [
            int(any(labels_array[i] == 1 for i in indices_by_participant[pid]))
            for pid in participants
        ],
        dtype=np.int64,
    )
    participant_has_nonfall = np.array(
        [
            int(any(labels_array[i] == 0 for i in indices_by_participant[pid]))
            for pid in participants
        ],
        dtype=np.int64,
    )
    participant_strata = participant_has_fall * 2 + participant_has_nonfall
    populated_strata = np.bincount(participant_strata)
    if np.min(populated_strata[populated_strata > 0]) < 2:
        raise ValueError(
            "Not enough participants in each label-presence group for a "
            "stratified train/validation/test split."
        )

    test_count = max(1, round(len(participants) * 0.20))
    remaining_participants, test_participants = train_test_split(
        participants,
        test_size=test_count,
        random_state=seed,
        stratify=participant_strata,
    )

    strata_by_participant = dict(zip(participants, participant_strata))
    remaining_strata = np.array(
        [strata_by_participant[pid] for pid in remaining_participants]
    )
    validation_count = max(1, round(len(participants) * 0.20))
    if validation_count >= len(remaining_participants):
        raise ValueError("Not enough participants remain for training.")

    train_participants, validation_participants = train_test_split(
        remaining_participants,
        test_size=validation_count,
        random_state=validation_seed,
        stratify=remaining_strata,
    )

    split_indices = {}
    for split_name, split_participants in (
        ("train", train_participants),
        ("validation", validation_participants),
        ("test", test_participants),
    ):
        split_indices[split_name] = np.array(
            [
                index
                for participant_id in split_participants
                for index in indices_by_participant[str(participant_id)]
            ],
            dtype=np.int64,
        )

    validate_split_indices(split_indices, participant_ids, labels)
    return split_indices


def validate_split_indices(
    split_indices: Mapping[str, np.ndarray],
    participant_ids: Sequence[str],
    labels: Sequence[int],
) -> None:
    """Check that splits are complete, disjoint, and contain both classes."""
    expected_names = {"train", "validation", "test"}
    if set(split_indices) != expected_names:
        raise ValueError(f"Expected splits named {sorted(expected_names)}.")

    all_indices = []
    split_participants = {}
    labels_array = np.asarray(labels, dtype=np.int64)
    participants_array = np.asarray(participant_ids, dtype=str)
    for split_name, indices in split_indices.items():
        if len(indices) == 0:
            raise ValueError(f"The {split_name} split is empty.")
        if set(np.unique(labels_array[indices])) != {0, 1}:
            raise ValueError(f"The {split_name} split must contain both classes.")
        split_participants[split_name] = set(participants_array[indices])
        all_indices.extend(indices.tolist())

    if len(all_indices) != len(set(all_indices)):
        raise ValueError("A recording appears in more than one split.")
    if set(all_indices) != set(range(len(labels_array))):
        raise ValueError("The splits do not cover every recording exactly once.")

    names = sorted(expected_names)
    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1 :]:
            overlap = split_participants[left_name] & split_participants[right_name]
            if overlap:
                raise ValueError(
                    f"Participant leakage between {left_name} and {right_name}: "
                    f"{sorted(overlap)}"
                )


def normalize_splits(
    training_data: np.ndarray,
    other_splits: Mapping[str, np.ndarray],
) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Fit per-axis standardization on training data and apply it to each split."""
    if training_data.ndim != 3 or training_data.shape[-1] != len(FEATURE_NAMES):
        raise ValueError("Training data must have shape (recordings, time, 3).")
    if not np.isfinite(training_data).all():
        raise ValueError("Training data contains missing or invalid values.")

    mean = training_data.mean(axis=(0, 1), dtype=np.float64)
    standard_deviation = training_data.std(axis=(0, 1), dtype=np.float64)
    if np.any(standard_deviation == 0):
        raise ValueError("A training feature has zero variance.")

    normalized_training = (
        (training_data - mean) / standard_deviation
    ).astype(np.float32)
    normalized_others = {}
    for split_name, data in other_splits.items():
        if data.ndim != 3 or data.shape[1:] != training_data.shape[1:]:
            raise ValueError(f"{split_name} data has an incompatible shape.")
        if not np.isfinite(data).all():
            raise ValueError(f"{split_name} data contains missing or invalid values.")
        normalized_others[split_name] = (
            (data - mean) / standard_deviation
        ).astype(np.float32)

    return (
        normalized_training,
        normalized_others,
        mean.astype(np.float32),
        standard_deviation.astype(np.float32),
    )


def _read_recording(csv_path: Path) -> Tuple[np.ndarray, int, str, str]:
    metadata = read_umafall_metadata(csv_path)
    movement_label = metadata.get("Type of Movement")
    if movement_label not in {"TRUE", "FALSE"}:
        raise ValueError(
            f"Missing or unsupported movement label in {csv_path.name}: "
            f"{movement_label!r}"
        )

    participant_id = metadata.get("Name", "").strip()
    if not participant_id:
        raise ValueError(f"Missing participant name in {csv_path.name}.")

    data = load_umafall_csv(
        csv_path,
        sensor_types=[SENSOR_TYPE_ACCELEROMETER],
        sensor_ids=[SENSOR_ID_SMARTPHONE],
        strict=True,
    )
    values = data.loc[:, FEATURE_NAMES].to_numpy(dtype=np.float64)
    timestamps = data["timestamp"].to_numpy(dtype=np.float64)
    sequence = resample_recording(timestamps, values)
    label = int(movement_label == "TRUE")
    return sequence, label, participant_id, csv_path.stem


def _class_counts(labels: np.ndarray) -> Dict[str, int]:
    return {
        "non_fall": int(np.count_nonzero(labels == 0)),
        "fall": int(np.count_nonzero(labels == 1)),
    }


def _save_split(
    output_path: Path,
    sequences: np.ndarray,
    labels: np.ndarray,
    participant_ids: Sequence[str],
    recording_ids: Sequence[str],
) -> None:
    np.savez_compressed(
        output_path,
        X=sequences.astype(np.float32),
        y=labels.astype(np.uint8),
        participant_ids=np.asarray(participant_ids, dtype=str),
        recording_ids=np.asarray(recording_ids, dtype=str),
        feature_names=np.asarray(FEATURE_NAMES, dtype=str),
    )


def preprocess_dataset(
    source_directory: Path = SOURCE_DIRECTORY,
    output_directory: Path = OUTPUT_DIRECTORY,
) -> Dict[str, object]:
    """Create resampled, normalized and participant-disjoint NPZ datasets."""
    if not source_directory.is_dir():
        raise FileNotFoundError(f"UMAFall source directory not found: {source_directory}")

    csv_paths = sorted(source_directory.glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No UMAFall CSV files found in {source_directory}")

    sequences = []
    labels = []
    participant_ids = []
    recording_ids = []
    for csv_path in csv_paths:
        sequence, label, participant_id, recording_id = _read_recording(csv_path)
        sequences.append(sequence)
        labels.append(label)
        participant_ids.append(participant_id)
        recording_ids.append(recording_id)

    raw_sequences = np.stack(sequences).astype(np.float32)
    labels_array = np.asarray(labels, dtype=np.uint8)
    split_indices = split_by_participant(participant_ids, labels_array)

    training_data = raw_sequences[split_indices["train"]]
    other_raw_splits = {
        split_name: raw_sequences[indices]
        for split_name, indices in split_indices.items()
        if split_name != "train"
    }
    training_data, normalized_other_splits, mean, standard_deviation = (
        normalize_splits(training_data, other_raw_splits)
    )

    normalized_splits = {"train": training_data, **normalized_other_splits}
    output_directory.mkdir(parents=True, exist_ok=True)
    for split_name, indices in split_indices.items():
        _save_split(
            output_directory / f"{split_name}.npz",
            normalized_splits[split_name],
            labels_array[indices],
            [participant_ids[index] for index in indices],
            [recording_ids[index] for index in indices],
        )

    np.savez_compressed(
        output_directory / "normalization.npz",
        mean=mean,
        standard_deviation=standard_deviation,
        feature_names=np.asarray(FEATURE_NAMES, dtype=str),
        fitted_on="train",
    )

    split_summary = {}
    for split_name, indices in split_indices.items():
        split_summary[split_name] = {
            "recordings": int(len(indices)),
            "participants": sorted({participant_ids[index] for index in indices}),
            "class_counts": _class_counts(labels_array[indices]),
        }

    config = {
        "source_directory": str(source_directory.relative_to(PROJECT_ROOT)),
        "sensor_type": SENSOR_TYPE_ACCELEROMETER,
        "sensor_id": SENSOR_ID_SMARTPHONE,
        "feature_names": list(FEATURE_NAMES),
        "target_timesteps": FIXED_TIMESTEPS,
        "label_mapping": {"FALSE": 0, "TRUE": 1},
        "label_granularity": "recording",
        "window_policy": "one full recording per sequence",
        "timestamp_unit": "not specified in source header; used only for ordering/interpolation",
        "normalization": "per-feature standardization fit on training recordings only",
        "split_method": "participant-disjoint; stratified by participant label presence",
        "random_seeds": {
            "test_split": RANDOM_SEED,
            "validation_split": VALIDATION_SEED,
        },
        "total_recordings": int(len(csv_paths)),
        "total_participants": len(set(participant_ids)),
        "class_counts": _class_counts(labels_array),
        "splits": split_summary,
        "normalization_mean": mean.tolist(),
        "normalization_standard_deviation": standard_deviation.tolist(),
    }
    (output_directory / "preprocessing_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    report_lines = [
        "# UMAFall sensor preprocessing report",
        "",
        "## Source and input",
        "",
        f"- Source: `{config['source_directory']}` (corrected UMAFall copy)",
        f"- Recordings: {len(csv_paths)} from {len(set(participant_ids))} participants.",
        f"- Labels: `FALSE` = non-fall; `TRUE` = fall, taken from recording metadata.",
        f"- Class counts: {config['class_counts']}.",
        "- Sensor: smartphone accelerometer (`sensor_type=0`, `sensor_id=0`),",
        "  which is consistently present in the inspected recordings.",
        f"- Features: {', '.join(FEATURE_NAMES)}.",
        f"- Output sequence shape per recording: ({FIXED_TIMESTEPS}, 3).",
        "- Each complete recording is interpolated across its observed timestamp",
        "  range. The source does not specify timestamp units; no unit conversion",
        "  or absolute sampling-rate claim is made.",
        "",
        "## Labels and limitations",
        "",
        "- Labels apply to whole recordings. The source does not provide fall",
        "  onset/offset timestamps, so this dataset supports trial-level",
        "  classification, not verified event-localized window labels.",
        "- All data rows passed strict numeric/schema checks after trimming",
        "  trailing empty CSV fields; no malformed rows were skipped.",
        "- This is a research prototype and is not medically validated.",
        "",
        "## Participant-disjoint splits",
        "",
        "| Split | Recordings | Non-fall | Fall | Participants |",
        "|---|---:|---:|---:|---|",
    ]
    for split_name in ("train", "validation", "test"):
        summary = split_summary[split_name]
        counts = summary["class_counts"]
        report_lines.append(
            f"| {split_name} | {summary['recordings']} | {counts['non_fall']} "
            f"| {counts['fall']} | {', '.join(summary['participants'])} |"
        )
    report_lines.extend(
        [
            "",
            "Participants are assigned as whole groups before model input is",
            "normalized. The mean and standard deviation are fitted only on the",
            "training split and then applied unchanged to validation and test.",
            "",
            "## Artifacts",
            "",
            "- `train.npz`, `validation.npz`, `test.npz`: normalized `X`, binary",
            "  `y`, participant IDs, recording IDs, and feature names.",
            "- `normalization.npz`: training-only per-feature mean and standard",
            "  deviation.",
            "- `preprocessing_config.json`: machine-readable settings and split",
            "  membership.",
        ]
    )
    (output_directory / "preprocessing_report.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )

    LOGGER.info(
        "Preprocessed %d recordings into %s",
        len(csv_paths),
        output_directory,
    )
    return config


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    config = preprocess_dataset()
    print(json.dumps(config["splits"], indent=2))
    print(f"Output directory: {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    main()
