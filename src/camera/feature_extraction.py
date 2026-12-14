"""Extract recording-level pose feature sequences from FallGuard videos."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ADL_DIRECTORY = PROJECT_ROOT / "dataset" / "raw" / "videos_ADL"
FALL_DIRECTORY = PROJECT_ROOT / "dataset" / "raw" / "videos_FALL"
OUTPUT_DIRECTORY = PROJECT_ROOT / "dataset" / "processed" / "camera"
REPORT_DIRECTORY = PROJECT_ROOT / "reports"
FIGURE_DIRECTORY = OUTPUT_DIRECTORY / "visualizations"
DEFAULT_POSE_MODEL = PROJECT_ROOT / "models" / "camera" / "pose_landmarker_lite.task"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg", ".wmv", ".webm"}
TARGET_FPS = 10.0
VISIBILITY_THRESHOLD = 0.5
STABILITY_WINDOW = 5
FIXED_MAX_FRAMES = 540

LANDMARK_NAMES = (
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
LANDMARK_IDS = (11, 12, 23, 24, 25, 26, 27, 28)


def discover_camera_videos(
    adl_directory: Path = ADL_DIRECTORY,
    fall_directory: Path = FALL_DIRECTORY,
) -> List[Dict[str, object]]:
    """Discover all supported ADL and FALL recordings without absolute hardcoding."""
    recordings: List[Dict[str, object]] = []
    for label, directory in (("ADL", adl_directory), ("FALL", fall_directory)):
        if not directory.is_dir():
            raise FileNotFoundError(f"Camera video directory not found: {directory}")
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                activity = path.stem
                if activity.upper().startswith("ADL-"):
                    activity = activity[4:].strip("_")
                elif activity.upper().startswith("FALL-"):
                    activity = activity[5:].strip("_")
                recordings.append(
                    {
                        "path": path,
                        "recording_id": path.stem,
                        "activity": activity,
                        "label": 0 if label == "ADL" else 1,
                        "label_name": label,
                    }
                )
    if not recordings:
        raise FileNotFoundError("No camera recordings found.")
    return recordings


def normalize_landmarks(
    pose_landmarks: Sequence[object],
    landmark_ids: Sequence[int] = LANDMARK_IDS,
    visibility_threshold: float = VISIBILITY_THRESHOLD,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize critical landmarks relative to hip center and body scale.

    The result is:
    - relative coordinates in a body-centered, body-scale frame;
    - visibility values;
    - a pose-valid mask.

    Low-visibility or missing landmarks become NaN and are never interpolated
    or assigned an artificial label.
    """
    normalized = np.full((len(landmark_ids), 2), np.nan, dtype=np.float32)
    visibility = np.full(len(landmark_ids), np.nan, dtype=np.float32)
    valid_mask = np.zeros(len(landmark_ids), dtype=bool)

    if not pose_landmarks:
        return normalized, visibility, valid_mask

    raw_coordinates = np.full((len(landmark_ids), 2), np.nan, dtype=np.float32)
    for position, landmark_id in enumerate(landmark_ids):
        if len(pose_landmarks) == len(landmark_ids):
            landmark = pose_landmarks[position]
        elif landmark_id < len(pose_landmarks):
            landmark = pose_landmarks[landmark_id]
        else:
            continue
        landmark_visibility = float(getattr(landmark, "visibility", 1.0))
        visibility[position] = landmark_visibility
        if (
            np.isfinite(landmark.x)
            and np.isfinite(landmark.y)
            and np.isfinite(landmark_visibility)
            and landmark_visibility >= visibility_threshold
        ):
            raw_coordinates[position] = [landmark.x, landmark.y]
            valid_mask[position] = True

    left_hip = raw_coordinates[2]
    right_hip = raw_coordinates[3]
    left_shoulder = raw_coordinates[0]
    right_shoulder = raw_coordinates[1]
    if np.isfinite(left_hip).all() and np.isfinite(right_hip).all():
        hip_center = (left_hip + right_hip) / 2.0
    elif np.isfinite(left_hip).all():
        hip_center = left_hip
    elif np.isfinite(right_hip).all():
        hip_center = right_hip
    else:
        hip_center = None

    if hip_center is None:
        normalized[:] = np.nan
        valid_mask[:] = False
        return normalized, visibility, valid_mask

    shoulder_width = np.nan
    hip_width = np.nan
    shoulder_hip_height = np.nan
    if np.isfinite(left_shoulder).all() and np.isfinite(right_shoulder).all():
        shoulder_center = (left_shoulder + right_shoulder) / 2.0
        shoulder_width = float(np.linalg.norm(right_shoulder - left_shoulder))
        shoulder_hip_height = float(np.linalg.norm(shoulder_center - hip_center))
    if np.isfinite(left_hip).all() and np.isfinite(right_hip).all():
        hip_width = float(np.linalg.norm(right_hip - left_hip))

    valid_scales = [
        value
        for value in (shoulder_width, hip_width, shoulder_hip_height)
        if np.isfinite(value) and value > 1e-6
    ]
    body_scale = max(valid_scales) if valid_scales else 1e-6
    normalized[valid_mask] = (raw_coordinates[valid_mask] - hip_center) / body_scale
    return normalized, visibility, valid_mask


def body_geometry(
    normalized_landmarks: np.ndarray,
    visibility: np.ndarray,
    valid_mask: np.ndarray,
) -> Dict[str, float]:
    """Calculate body position and pose geometry for one frame."""
    left_shoulder = normalized_landmarks[0]
    right_shoulder = normalized_landmarks[1]
    left_hip = normalized_landmarks[2]
    right_hip = normalized_landmarks[3]

    shoulder_valid = np.isfinite(left_shoulder).all() and np.isfinite(right_shoulder).all()
    hip_valid = np.isfinite(left_hip).all() and np.isfinite(right_hip).all()
    shoulder_center = (
        (left_shoulder + right_shoulder) / 2.0
        if shoulder_valid
        else np.array([np.nan, np.nan], dtype=np.float32)
    )
    hip_center = (
        (left_hip + right_hip) / 2.0
        if hip_valid
        else np.array([np.nan, np.nan], dtype=np.float32)
    )
    if np.isfinite(shoulder_center).all() and np.isfinite(hip_center).all():
        shoulder_vector = shoulder_center - hip_center
        body_tilt_degrees = float(
            np.degrees(
                np.arctan2(
                    abs(float(shoulder_vector[0])),
                    max(abs(float(shoulder_vector[1])), 1e-6),
                )
            )
        )
        body_vertical_position = float(
            np.nanmean([shoulder_center[1], hip_center[1]])
        )
        body_horizontal_position = float(
            np.nanmean([shoulder_center[0], hip_center[0]])
        )
    else:
        body_tilt_degrees = np.nan
        body_vertical_position = np.nan
        body_horizontal_position = np.nan

    hip_trajectory_x = float(hip_center[0]) if np.isfinite(hip_center).all() else np.nan
    hip_trajectory_y = float(hip_center[1]) if np.isfinite(hip_center).all() else np.nan
    finite_visibility = visibility[np.isfinite(visibility)]
    mean_visibility = (
        float(np.mean(finite_visibility)) if len(finite_visibility) else 0.0
    )
    return {
        "body_vertical_position": body_vertical_position,
        "body_horizontal_position": body_horizontal_position,
        "body_tilt_degrees": body_tilt_degrees,
        "hip_trajectory_x": hip_trajectory_x,
        "hip_trajectory_y": hip_trajectory_y,
        "mean_landmark_visibility": mean_visibility,
        "pose_present": float(np.any(valid_mask)),
    }


def temporal_feature_names() -> List[str]:
    """Return the exact per-frame feature matrix columns."""
    names: List[str] = []
    for landmark_name in LANDMARK_NAMES:
        names.extend(
            [
                f"{landmark_name}_x_norm",
                f"{landmark_name}_y_norm",
                f"{landmark_name}_visibility",
            ]
        )
    names.extend(
        [
            "body_vertical_position",
            "body_vertical_displacement",
            "body_tilt_degrees",
            "hip_trajectory_x",
            "hip_trajectory_y",
            "joint_velocity_mean",
            "body_horizontal_velocity",
            "body_vertical_velocity",
            "landmark_stability",
            "sudden_body_position_change",
            "mean_landmark_visibility",
            "pose_present",
        ]
    )
    names.extend([f"{landmark_name}_joint_velocity" for landmark_name in LANDMARK_NAMES])
    names.extend([f"{landmark_name}_stability" for landmark_name in LANDMARK_NAMES])
    return names


def derive_temporal_features(
    normalized_positions: np.ndarray,
    body_geometry_rows: np.ndarray,
    timestamps_ms: np.ndarray,
) -> np.ndarray:
    """Add displacement, velocities, stability and sudden-change features."""
    frame_count = len(normalized_positions)
    base_rows = np.asarray(body_geometry_rows, dtype=np.float32)
    base_feature_count = normalized_positions.shape[1] * normalized_positions.shape[2]
    landmark_positions = normalized_positions.reshape(frame_count, base_feature_count)

    # Start from x/y/visibility values plus the geometry columns.
    visibility_values = landmark_positions[:, 2::3]
    x_values = landmark_positions[:, 0::3]
    y_values = landmark_positions[:, 1::3]
    landmark_xyz = np.concatenate(
        [
            x_values[:, :, None],
            y_values[:, :, None],
            visibility_values[:, :, None],
        ],
        axis=2,
    )
    landmark_xyz = landmark_xyz.reshape(frame_count, -1)

    body_vertical = base_rows[:, 0]
    valid_initial = np.isfinite(body_vertical)
    first_valid_index = int(np.flatnonzero(valid_initial)[0]) if valid_initial.any() else None
    vertical_displacement = np.full(frame_count, np.nan, dtype=np.float32)
    if first_valid_index is not None:
        vertical_displacement[first_valid_index:] = (
            body_vertical[first_valid_index:] - body_vertical[first_valid_index]
        )

    body_horizontal = base_rows[:, 1]
    joint_positions = landmark_xyz[:, 0 :: 3]
    joint_positions = np.concatenate(
        [
            x_values[:, :, None],
            y_values[:, :, None],
        ],
        axis=2,
    )
    joint_velocities = np.full(
        (frame_count, len(LANDMARK_NAMES)), np.nan, dtype=np.float32
    )
    horizontal_velocity = np.full(frame_count, np.nan, dtype=np.float32)
    vertical_velocity = np.full(frame_count, np.nan, dtype=np.float32)
    if frame_count:
        if np.isfinite(joint_positions[0]).any():
            joint_velocities[0] = 0.0
        if np.isfinite(body_horizontal[0]):
            horizontal_velocity[0] = 0.0
        if np.isfinite(body_vertical[0]):
            vertical_velocity[0] = 0.0
    for frame_index in range(1, frame_count):
        elapsed_seconds = (
            float(timestamps_ms[frame_index] - timestamps_ms[frame_index - 1])
            / 1000.0
        )
        if elapsed_seconds <= 0:
            continue
        displacement = joint_positions[frame_index] - joint_positions[frame_index - 1]
        joint_velocities[frame_index] = np.linalg.norm(
            displacement, axis=1
        ) / elapsed_seconds
        if np.isfinite(body_horizontal[frame_index]) and np.isfinite(
            body_horizontal[frame_index - 1]
        ):
            horizontal_velocity[frame_index] = (
                body_horizontal[frame_index] - body_horizontal[frame_index - 1]
            ) / elapsed_seconds
        if np.isfinite(body_vertical[frame_index]) and np.isfinite(
            body_vertical[frame_index - 1]
        ):
            vertical_velocity[frame_index] = (
                body_vertical[frame_index] - body_vertical[frame_index - 1]
            ) / elapsed_seconds

    joint_velocity_mean = np.full(frame_count, np.nan, dtype=np.float32)
    for frame_index in range(frame_count):
        values = joint_velocities[frame_index]
        finite_values = values[np.isfinite(values)]
        if len(finite_values):
            joint_velocity_mean[frame_index] = float(np.mean(finite_values))
    stability = np.full(
        (frame_count, len(LANDMARK_NAMES)), np.nan, dtype=np.float32
    )
    for landmark_index in range(len(LANDMARK_NAMES)):
        landmark_x = joint_positions[:, landmark_index, 0]
        landmark_y = joint_positions[:, landmark_index, 1]
        for frame_index in range(frame_count):
            start = max(0, frame_index - STABILITY_WINDOW + 1)
            window_x = landmark_x[start : frame_index + 1]
            window_y = landmark_y[start : frame_index + 1]
            valid = np.isfinite(window_x) & np.isfinite(window_y)
            if np.count_nonzero(valid) >= 1:
                stability[frame_index, landmark_index] = float(
                    np.mean(
                        [
                            np.std(window_x[valid]),
                            np.std(window_y[valid]),
                        ]
                    )
                )

    landmark_stability = np.full(frame_count, np.nan, dtype=np.float32)
    for frame_index in range(frame_count):
        values = stability[frame_index]
        finite_values = values[np.isfinite(values)]
        if len(finite_values):
            landmark_stability[frame_index] = float(np.mean(finite_values))
    sudden_change = np.full(frame_count, np.nan, dtype=np.float32)
    if np.isfinite(body_vertical[0]):
        sudden_change[0] = 0.0
    sudden_change[1:] = np.abs(
        np.diff(body_vertical)
    )
    base_temporal = np.column_stack(
        [
            body_geometry_rows[:, 0],
            vertical_displacement,
            body_geometry_rows[:, 2],
            body_geometry_rows[:, 3],
            body_geometry_rows[:, 4],
            joint_velocity_mean,
            horizontal_velocity,
            vertical_velocity,
            landmark_stability,
            sudden_change,
            body_geometry_rows[:, 5],
            body_geometry_rows[:, 6],
        ]
    )
    feature_matrix = np.column_stack(
        [
            landmark_xyz,
            base_temporal,
            joint_velocities,
            stability,
        ]
    )
    feature_matrix = np.asarray(feature_matrix, dtype=np.float32)
    if np.isnan(feature_matrix).any():
        pass
    return feature_matrix


def extract_video_features(
    video_path: Path,
    pose_model_path: Path,
    label: int,
    recording_id: str,
    activity: str,
    target_fps: float = TARGET_FPS,
) -> Dict[str, object]:
    """Process one complete recording at approximately 10 FPS."""
    if not pose_model_path.is_file():
        raise FileNotFoundError(f"MediaPipe Pose model not found: {pose_model_path}")
    if not video_path.is_file():
        raise FileNotFoundError(f"Camera recording not found: {video_path}")

    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision
    except ImportError as error:
        raise RuntimeError("MediaPipe Tasks is required for feature extraction.") from error

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"OpenCV could not open {video_path}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    source_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_interval = max(1, int(round(source_fps / target_fps)))

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(pose_model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    normalized_sequences: List[np.ndarray] = []
    visibility_sequences: List[np.ndarray] = []
    valid_masks: List[np.ndarray] = []
    geometry_rows: List[np.ndarray] = []
    timestamps_ms: List[int] = []
    source_frames: List[int] = []
    pose_present_count = 0

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        frame_index = 0
        while True:
            success, frame = capture.read()
            if not success:
                break
            if frame_index % frame_interval == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int(round(frame_index / source_fps * 1000))
                pose_result = landmarker.detect_for_video(image, timestamp_ms)
                poses = pose_result.pose_landmarks
                if poses:
                    normalized, visibility, valid_mask = normalize_landmarks(
                        poses[0],
                    )
                    pose_present_count += 1
                else:
                    normalized = np.full((len(LANDMARK_IDS), 2), np.nan, np.float32)
                    visibility = np.full(len(LANDMARK_IDS), np.nan, np.float32)
                    valid_mask = np.zeros(len(LANDMARK_IDS), dtype=bool)
                geometry = body_geometry(normalized, visibility, valid_mask)
                normalized_sequences.append(normalized)
                visibility_sequences.append(visibility)
                valid_masks.append(valid_mask)
                geometry_rows.append(
                    np.array(
                        [
                            geometry["body_vertical_position"],
                            geometry["body_horizontal_position"],
                            geometry["body_tilt_degrees"],
                            geometry["hip_trajectory_x"],
                            geometry["hip_trajectory_y"],
                            geometry["mean_landmark_visibility"],
                            geometry["pose_present"],
                        ],
                        dtype=np.float32,
                    )
                )
                timestamps_ms.append(timestamp_ms)
                source_frames.append(frame_index)
            frame_index += 1
    capture.release()

    if not normalized_sequences:
        raise ValueError(f"No frames could be sampled from {video_path}")

    normalized_array = np.stack(normalized_sequences).astype(np.float32)
    visibility_array = np.stack(visibility_sequences).astype(np.float32)
    valid_mask_array = np.stack(valid_masks).astype(bool)
    geometry_array = np.stack(geometry_rows).astype(np.float32)
    timestamp_array = np.asarray(timestamps_ms, dtype=np.int64)
    landmark_xyz_with_visibility = np.concatenate(
        [
            normalized_array,
            visibility_array[:, :, None],
        ],
        axis=2,
    )
    features = derive_temporal_features(
        landmark_xyz_with_visibility,
        geometry_array,
        timestamp_array,
    )

    frame_count = len(features)
    pose_present = valid_mask_array.any(axis=1)
    finite_landmarks = np.isfinite(normalized_array)
    mean_visible_landmarks = np.mean(
        np.sum(valid_mask_array, axis=1),
        dtype=np.float64,
    )
    mean_visibility = float(
        np.nanmean(visibility_array)
        if np.isfinite(visibility_array).any()
        else 0.0
    )
    return {
        "recording_id": recording_id,
        "activity": activity,
        "label": int(label),
        "label_name": "FALL" if label == 1 else "ADL",
        "video_path": str(video_path),
        "source_fps": float(source_fps),
        "source_frame_count": int(source_frame_count),
        "source_width": source_width,
        "source_height": source_height,
        "sampled_frame_count": int(frame_count),
        "source_sampled_frames": np.asarray(source_frames, dtype=np.int32),
        "timestamps_ms": timestamp_array,
        "normalized_landmarks": normalized_array,
        "landmark_visibility": visibility_array,
        "valid_landmark_mask": valid_mask_array,
        "frame_features": features,
        "feature_names": temporal_feature_names(),
        "duration_seconds": float(
            (timestamp_array[-1] - timestamp_array[0]) / 1000.0
        )
        if len(timestamp_array) > 1
        else 0.0,
        "pose_detected_frames": int(pose_present_count),
        "pose_detection_rate": float(pose_present_count / frame_count),
        "mean_visible_landmarks": float(mean_visible_landmarks),
        "mean_landmark_visibility": mean_visibility,
    }


def save_recording_features(
    result: Mapping[str, object],
    output_directory: Path,
) -> Path:
    """Save one recording's variable-length frame features and CSV metadata."""
    output_directory.mkdir(parents=True, exist_ok=True)
    recording_id = str(result["recording_id"])
    npz_path = output_directory / f"{recording_id}.npz"
    np.savez_compressed(
        npz_path,
        recording_id=np.asarray(recording_id),
        activity=np.asarray(str(result["activity"])),
        label=np.asarray(int(result["label"]), dtype=np.uint8),
        label_name=np.asarray(str(result["label_name"])),
        video_path=np.asarray(str(result["video_path"])),
        source_fps=np.asarray(float(result["source_fps"]), dtype=np.float32),
        source_frame_count=np.asarray(int(result["source_frame_count"]), dtype=np.int32),
        sampled_frame_count=np.asarray(int(result["sampled_frame_count"]), dtype=np.int32),
        source_sampled_frames=result["source_sampled_frames"],
        timestamps_ms=result["timestamps_ms"],
        normalized_landmarks=result["normalized_landmarks"],
        landmark_visibility=result["landmark_visibility"],
        valid_landmark_mask=result["valid_landmark_mask"],
        frame_features=result["frame_features"],
        feature_names=np.asarray(result["feature_names"], dtype=str),
    )

    csv_path = output_directory / f"{recording_id}_frames.csv"
    feature_names = list(result["feature_names"])
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            ["recording_id", "label", "label_name", "source_frame", "timestamp_ms"]
            + feature_names
        )
        frame_features = result["frame_features"]
        source_frames = result["source_sampled_frames"]
        timestamps = result["timestamps_ms"]
        for frame_index in range(len(frame_features)):
            row = [
                recording_id,
                int(result["label"]),
                str(result["label_name"]),
                int(source_frames[frame_index]),
                int(timestamps[frame_index]),
            ]
            row.extend(
                [
                    "" if not np.isfinite(value) else float(value)
                    for value in frame_features[frame_index]
                ]
            )
            writer.writerow(row)
    return npz_path


def save_combined_dataset(
    results: Sequence[Mapping[str, object]],
    output_directory: Path,
) -> Dict[str, object]:
    """Save fixed-frame, padded sequences while retaining every per-recording mask."""
    frame_feature_count = len(results[0]["feature_names"])
    fixed_frame_count = FIXED_MAX_FRAMES
    sample_count = len(results)
    padded_features = np.full(
        (sample_count, fixed_frame_count, frame_feature_count),
        np.nan,
        dtype=np.float32,
    )
    valid_frame_mask = np.zeros(
        (sample_count, fixed_frame_count),
        dtype=bool,
    )
    labels = np.asarray([int(result["label"]) for result in results], dtype=np.uint8)
    label_names = np.asarray(
        [str(result["label_name"]) for result in results],
        dtype=str,
    )
    recording_ids = np.asarray(
        [str(result["recording_id"]) for result in results],
        dtype=str,
    )
    activities = np.asarray(
        [str(result["activity"]) for result in results],
        dtype=str,
    )
    actual_frame_counts = np.asarray(
        [int(result["sampled_frame_count"]) for result in results],
        dtype=np.int32,
    )
    if np.max(actual_frame_counts) > fixed_frame_count:
        raise ValueError(
            "A recording has more than the fixed frame limit; increase "
            "FIXED_MAX_FRAMES instead of cropping or discarding frames."
        )

    for sample_index, result in enumerate(results):
        frame_features = result["frame_features"].astype(np.float32, copy=False)
        frame_count = len(frame_features)
        padded_features[sample_index, :frame_count] = frame_features
        valid_frame_mask[sample_index, :frame_count] = True

    combined_path = output_directory / "camera_feature_sequences.npz"
    np.savez_compressed(
        combined_path,
        frame_features=padded_features,
        valid_frame_mask=valid_frame_mask,
        labels=labels,
        label_names=label_names,
        recording_ids=recording_ids,
        activities=activities,
        actual_frame_counts=actual_frame_counts,
        feature_names=np.asarray(results[0]["feature_names"], dtype=str),
        fixed_frame_count=np.asarray(fixed_frame_count, dtype=np.int32),
    )
    return {
        "path": combined_path,
        "shape": padded_features.shape,
        "frame_feature_count": frame_feature_count,
    }


def summarize_results(results: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    """Summarize per-recording processing without generating any model metrics."""
    adl_results = [result for result in results if int(result["label"]) == 0]
    fall_results = [result for result in results if int(result["label"]) == 1]
    return {
        "recording_count": len(results),
        "label_counts": {
            "ADL": len(adl_results),
            "FALL": len(fall_results),
        },
        "sampled_frames": sum(int(result["sampled_frame_count"]) for result in results),
        "frame_count_range": [
            min(int(result["sampled_frame_count"]) for result in results),
            max(int(result["sampled_frame_count"]) for result in results),
        ],
        "pose_detected_frames": sum(
            int(result["pose_detected_frames"]) for result in results
        ),
        "pose_detection_rate": (
            sum(int(result["pose_detected_frames"]) for result in results)
            / sum(int(result["sampled_frame_count"]) for result in results)
        ),
        "mean_visible_landmarks": float(
            np.mean(
                [float(result["mean_visible_landmarks"]) for result in results],
                dtype=np.float64,
            )
        ),
        "mean_landmark_visibility": float(
            np.mean(
                [float(result["mean_landmark_visibility"]) for result in results],
                dtype=np.float64,
            )
        ),
    }


def write_summary_csv(
    results: Sequence[Mapping[str, object]],
    output_path: Path,
) -> None:
    """Write one verified summary row for every source recording."""
    fieldnames = [
        "recording_id",
        "activity",
        "label",
        "label_name",
        "video_path",
        "source_fps",
        "source_frame_count",
        "sampled_frame_count",
        "duration_seconds",
        "pose_detected_frames",
        "pose_detection_rate",
        "mean_visible_landmarks",
        "mean_landmark_visibility",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "recording_id": result["recording_id"],
                    "activity": result["activity"],
                    "label": int(result["label"]),
                    "label_name": result["label_name"],
                    "video_path": result["video_path"],
                    "source_fps": float(result["source_fps"]),
                    "source_frame_count": int(result["source_frame_count"]),
                    "sampled_frame_count": int(result["sampled_frame_count"]),
                    "duration_seconds": float(result["duration_seconds"]),
                    "pose_detected_frames": int(result["pose_detected_frames"]),
                    "pose_detection_rate": float(result["pose_detection_rate"]),
                    "mean_visible_landmarks": float(result["mean_visible_landmarks"]),
                    "mean_landmark_visibility": float(
                        result["mean_landmark_visibility"]
                    ),
                }
            )


def make_visualizations(
    results: Sequence[Mapping[str, object]],
    pose_model_path: Path,
    figure_directory: Path,
) -> List[Path]:
    """Create feature plots and representative Pose overlays."""
    figure_directory.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []
    feature_names = list(results[0]["feature_names"])
    feature_indices = {
        name: feature_names.index(name)
        for name in (
            "body_vertical_position",
            "body_tilt_degrees",
            "hip_trajectory_y",
            "joint_velocity_mean",
            "mean_landmark_visibility",
        )
    }
    representative = (
        next((result for result in results if int(result["label"]) == 0), results[0]),
        next((result for result in results if int(result["label"]) == 1), results[-1]),
    )
    figure, axes = plt.subplots(
        len(feature_indices),
        1,
        figsize=(10, 10),
        sharex=True,
    )
    for row_index, (feature_name, feature_index) in enumerate(feature_indices.items()):
        axis = axes[row_index]
        for result in representative:
            frames = np.arange(len(result["frame_features"]))
            seconds = result["timestamps_ms"] / 1000.0
            axis.plot(
                seconds,
                result["frame_features"][:, feature_index],
                label=f"{result['label_name']}: {result['activity']}",
            )
        axis.set_ylabel(feature_name)
        axis.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Recording time (seconds)")
    axes[0].legend()
    figure.suptitle("Representative camera temporal features")
    figure.tight_layout()
    feature_plot = figure_directory / "representative_camera_features.png"
    figure.savefig(feature_plot, dpi=150)
    plt.close(figure)
    created.append(feature_plot)

    summary_plot = figure_directory / "camera_pose_detection_summary.png"
    figure, axis = plt.subplots(figsize=(12, 5))
    recording_ids = [str(result["recording_id"]) for result in results]
    detection_rates = [float(result["pose_detection_rate"]) for result in results]
    colors = ["tab:blue" if int(result["label"]) == 0 else "tab:red" for result in results]
    axis.bar(recording_ids, detection_rates, color=colors)
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Pose-detected frame fraction")
    axis.set_title("MediaPipe Pose success by recording")
    axis.tick_params(axis="x", rotation=65)
    figure.tight_layout()
    figure.savefig(summary_plot, dpi=150)
    plt.close(figure)
    created.append(summary_plot)

    if not pose_model_path.is_file():
        LOGGER.warning(
            "Pose model missing; representative pose overlay was not generated."
        )
        return created

    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision
    except ImportError:
        LOGGER.warning("MediaPipe unavailable; pose overlay was not generated.")
        return created

    overlay_rows = []
    for result in representative:
        video_path = Path(str(result["video_path"]))
        capture = cv2.VideoCapture(str(video_path))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        target_frame = min(frame_count - 1, frame_count // 2)
        capture.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        success, frame = capture.read()
        capture.release()
        if not success:
            continue

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(pose_model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            pose_result = landmarker.detect(mp_image)
        if pose_result.pose_landmarks:
            landmarks = pose_result.pose_landmarks[0]
            for landmark_id in LANDMARK_IDS:
                landmark = landmarks[landmark_id]
                if getattr(landmark, "visibility", 1.0) >= VISIBILITY_THRESHOLD:
                    cv2.circle(
                        frame,
                        (
                            int(landmark.x * frame.shape[1]),
                            int(landmark.y * frame.shape[0]),
                        ),
                        4,
                        (0, 0, 255),
                        -1,
                    )
        cv2.putText(
            frame,
            f"{result['label_name']}: {result['activity']}",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        overlay_rows.append((str(result["recording_id"]), frame))

    if overlay_rows:
        thumbnails = []
        for _, frame in overlay_rows:
            thumbnail = cv2.resize(frame, (640, 360))
            thumbnails.append(cv2.cvtColor(thumbnail, cv2.COLOR_BGR2RGB))
        figure, axes = plt.subplots(
            1,
            len(thumbnails),
            figsize=(12, 5),
        )
        if len(thumbnails) == 1:
            axes = [axes]
        for axis, thumbnail, (recording_id, _) in zip(
            axes,
            thumbnails,
            overlay_rows,
        ):
            axis.imshow(thumbnail)
            axis.set_title(recording_id)
            axis.axis("off")
        figure.tight_layout()
        overlay_path = figure_directory / "representative_pose_overlays.png"
        figure.savefig(overlay_path, dpi=150)
        plt.close(figure)
        created.append(overlay_path)
    return created


def write_feature_report(
    results: Sequence[Mapping[str, object]],
    summary: Mapping[str, object],
    combined: Mapping[str, object],
    figures: Sequence[Path],
    pose_model_path: Path,
) -> Path:
    """Write the Stage 8 processing report."""
    report_path = REPORT_DIRECTORY / "camera_feature_extraction.md"
    REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Camera feature extraction report",
        "",
        "## Processing decision",
        "",
        f"- Source labels: {summary['label_counts']}.",
        f"- Recordings processed: {summary['recording_count']}.",
        f"- Target frame sampling: approximately {TARGET_FPS:.1f} FPS.",
        f"- Total sampled frames: {summary['sampled_frames']}.",
        f"- Sampled-frame count range: {summary['frame_count_range'][0]} to "
        f"{summary['frame_count_range'][1]}.",
        f"- Overall Pose-detected frames: "
        f"{summary['pose_detected_frames']} "
        f"({summary['pose_detection_rate']:.1%}).",
        f"- Mean visible landmarks per frame: "
        f"{summary['mean_visible_landmarks']:.2f}.",
        f"- Mean landmark visibility: "
        f"{summary['mean_landmark_visibility']:.3f}.",
        f"- Pose model: `{pose_model_path}`.",
        "- Landmark set: left/right shoulder, left/right hip, left/right knee",
        "  and left/right ankle.",
        "- Landmarks below visibility 0.5 are stored as NaN and excluded",
        "  from normalization and geometry calculations.",
        "- No missing landmark is interpolated or filled with a learned value.",
        "- No frame is assigned an artificial FALL/NON-FALL label.",
        "",
        "## Normalization",
        "",
        "- Hip midpoint is the body origin.",
        "- Body scale is the largest usable value among shoulder width, hip",
        "  width and shoulder-to-hip distance.",
        "- X and Y landmark coordinates are divided by body scale after",
        "  subtracting the hip midpoint.",
        "- This makes position and motion independent of person size and",
        "  approximate camera distance.",
        "",
        "## Temporal features",
        "",
        "- Normalized x/y coordinates for each of eight critical landmarks.",
        "- Visibility for each landmark.",
        "- Body vertical and horizontal position.",
        "- Body vertical displacement relative to the first valid pose.",
        "- Body tilt from the shoulder-to-hip line relative to vertical.",
        "- Hip x/y trajectory.",
        "- Per-landmark and mean joint velocity.",
        "- Horizontal and vertical body velocity.",
        "- Five-frame landmark stability using window standard deviation.",
        "- Absolute change in body vertical position.",
        "- Mean pose visibility and pose-present indicator.",
        "",
        "## Output structure",
        "",
        f"- Combined sequences: `{combined['path']}`.",
        f"- Combined array shape: `{combined['shape']}`.",
        "- Padding is only for the combined fixed-frame array.",
        "- `valid_frame_mask` identifies real frames; padded entries remain NaN.",
        "- Per-recording NPZ files and frame CSV files are in",
        "  `dataset/processed/camera/recordings/`.",
        "- Recording labels remain 0=ADL and 1=FALL. They apply to complete",
        "  recordings only.",
        "",
        "## Per-recording summaries",
        "",
        "| Recording | Activity | Label | Sampled frames | Pose frames | "
        "Pose rate | Mean visible landmarks |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"| {result['recording_id']} | {result['activity']} | "
            f"{result['label_name']} | {result['sampled_frame_count']} | "
            f"{result['pose_detected_frames']} | "
            f"{result['pose_detection_rate']:.3f} | "
            f"{result['mean_visible_landmarks']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Visualizations",
            "",
        ]
    )
    for figure in figures:
        lines.append(f"- `{figure.relative_to(PROJECT_ROOT)}`.")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- The source has 11 recordings and no participant identifiers.",
            "- No participant-independent split or model evaluation is claimed.",
            "- The title/credit-card portions of clips can reduce or change",
            "  Pose detection quality.",
            "- Knees and ankles have lower visibility than shoulders and hips.",
            "- Low-visibility frames are omitted from geometry rather than",
            "  reconstructed.",
            "- Recording-level labels do not prove that every frame contains",
            "  the named activity.",
            "- This stage creates features only; no camera classifier was trained",
            "  and no camera accuracy was calculated.",
            "- Normalized features are suitable for future temporal modeling",
            "  but have not been medically or scientifically validated.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract MediaPipe Pose temporal features from FallGuard videos."
    )
    parser.add_argument("--adl-directory", type=Path, default=ADL_DIRECTORY)
    parser.add_argument("--fall-directory", type=Path, default=FALL_DIRECTORY)
    parser.add_argument("--output-directory", type=Path, default=OUTPUT_DIRECTORY)
    parser.add_argument("--pose-model", type=Path, default=DEFAULT_POSE_MODEL)
    parser.add_argument("--target-fps", type=float, default=TARGET_FPS)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    arguments = parse_arguments().parse_args()
    if arguments.target_fps <= 0:
        raise ValueError("target-fps must be positive.")
    if not arguments.pose_model.is_file():
        raise FileNotFoundError(
            f"MediaPipe Pose model not found: {arguments.pose_model}. "
            "Pass --pose-model to a local pose_landmarker_lite.task file."
        )

    recordings = discover_camera_videos(
        arguments.adl_directory,
        arguments.fall_directory,
    )
    recording_directory = arguments.output_directory / "recordings"
    recording_directory.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, object]] = []
    for recording in recordings:
        LOGGER.info("Extracting %s", recording["recording_id"])
        result = extract_video_features(
            Path(recording["path"]),
            arguments.pose_model,
            int(recording["label"]),
            str(recording["recording_id"]),
            str(recording["activity"]),
            target_fps=arguments.target_fps,
        )
        save_recording_features(result, recording_directory)
        results.append(result)

    combined = save_combined_dataset(results, arguments.output_directory)
    summary = summarize_results(results)
    write_summary_csv(
        results,
        arguments.output_directory / "camera_feature_summary.csv",
    )
    manifest = {
        "target_fps": float(arguments.target_fps),
        "visibility_threshold": VISIBILITY_THRESHOLD,
        "stability_window": STABILITY_WINDOW,
        "fixed_max_frames": FIXED_MAX_FRAMES,
        "feature_names": temporal_feature_names(),
        "landmark_names": list(LANDMARK_NAMES),
        "landmark_ids": list(LANDMARK_IDS),
        "label_mapping": {"ADL": 0, "FALL": 1},
        "participant_ids": "unavailable",
        "participant_split_claim": "not available",
        "pose_model": str(arguments.pose_model),
        "summary": summary,
        "recordings": [
            {
                "recording_id": result["recording_id"],
                "activity": result["activity"],
                "label": int(result["label"]),
                "label_name": result["label_name"],
                "sampled_frame_count": int(result["sampled_frame_count"]),
                "pose_detection_rate": float(result["pose_detection_rate"]),
            }
            for result in results
        ],
    }
    (arguments.output_directory / "camera_feature_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    figures = make_visualizations(
        results,
        arguments.pose_model,
        FIGURE_DIRECTORY,
    )
    report_path = write_feature_report(
        results,
        summary,
        combined,
        figures,
        arguments.pose_model,
    )
    LOGGER.info("Wrote camera features under %s", arguments.output_directory)
    LOGGER.info("Wrote feature report to %s", report_path)
    combined_output = dict(combined)
    combined_output["path"] = str(combined_output["path"])
    print(json.dumps({"summary": summary, "combined": combined_output}, indent=2))


if __name__ == "__main__":
    main()
