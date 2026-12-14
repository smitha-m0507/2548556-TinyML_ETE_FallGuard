"""Camera feature display service for uploaded videos."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from src.camera.feature_extraction import (
    LANDMARK_IDS,
    body_geometry,
    derive_temporal_features,
    extract_video_features,
    make_visualizations,
    normalize_landmarks,
    temporal_feature_names,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
POSE_MODEL_PATH = PROJECT_ROOT / "models" / "camera" / "pose_landmarker_lite.task"
CAMERA_REPORT_PATH = PROJECT_ROOT / "reports" / "camera_feature_extraction.md"
CAMERA_VISUALIZATION_DIRECTORY = (
    PROJECT_ROOT / "dataset" / "processed" / "camera" / "visualizations"
)

# Experimental heuristic thresholds. NOT medically validated; demo only.
EXPERIMENTAL_BODY_TILT_FALL_THRESHOLD = 45.0
EXPERIMENTAL_LOW_POSITION_THRESHOLD = 0.25
EXPERIMENTAL_SUDDEN_CHANGE_THRESHOLD = 0.12
EXPERIMENTAL_FALL_SCORE_THRESHOLD = 0.45


def analyze_uploaded_video(
    upload_path: Path,
    pose_model_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Extract camera features from an uploaded video; it does not predict FALL."""
    model_path = pose_model_path or POSE_MODEL_PATH
    if not model_path.is_file():
        raise FileNotFoundError(f"MediaPipe Pose model not found: {model_path}")
    if not upload_path.is_file():
        raise FileNotFoundError(f"Uploaded video not found: {upload_path}")

    result = extract_video_features(
        upload_path,
        model_path,
        label=0,
        recording_id=upload_path.stem,
        activity="uploaded_video",
        target_fps=10.0,
    )
    result["label"] = None
    result["label_name"] = "UNLABELED"
    return result


def analyze_live_frame(
    image_bgr: np.ndarray,
    pose_model_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Analyze a single live camera frame with MediaPipe Pose + experimental heuristic.

    The result is an EXPERIMENTAL heuristic classification, not a validated
    medical fall detector. Use only for demonstration.
    """
    model_path = pose_model_path or POSE_MODEL_PATH
    if not model_path.is_file():
        raise FileNotFoundError(f"MediaPipe Pose model not found: {model_path}")

    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision
    except ImportError as error:
        raise RuntimeError("MediaPipe Tasks is required for live camera analysis.") from error

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        pose_result = landmarker.detect(mp_image)
    poses = pose_result.pose_landmarks

    if poses:
        normalized, visibility, valid_mask = normalize_landmarks(poses[0])
        geometry = body_geometry(normalized, visibility, valid_mask)
        pose_present = bool(np.any(valid_mask))

        visible_points = []
        for lm in poses[0]:
            vis = float(getattr(lm, "visibility", 1.0))
            if vis >= 0.5 and np.isfinite(lm.x) and np.isfinite(lm.y):
                visible_points.append((float(lm.x), float(lm.y)))
        if visible_points:
            xs = [p[0] for p in visible_points]
            ys = [p[1] for p in visible_points]
            bbox = [min(xs), min(ys), max(xs), max(ys)]
        else:
            bbox = None
    else:
        normalized = np.full((len(LANDMARK_IDS), 2), np.nan, dtype=np.float32)
        visibility = np.full(len(LANDMARK_IDS), np.nan, dtype=np.float32)
        valid_mask = np.zeros(len(LANDMARK_IDS), dtype=bool)
        geometry = {
            "body_vertical_position": np.nan,
            "body_horizontal_position": np.nan,
            "body_tilt_degrees": np.nan,
            "hip_trajectory_x": np.nan,
            "hip_trajectory_y": np.nan,
            "mean_landmark_visibility": 0.0,
            "pose_present": 0.0,
        }
        pose_present = False
        bbox = None

    landmark_xyz_with_visibility = np.concatenate(
        [normalized, visibility[:, None]], axis=1
    )[None, :, :].astype(np.float32)

    geometry_row = np.array(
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
    ).reshape(1, -1)

    timestamps = np.array([0], dtype=np.int64)

    features = derive_temporal_features(
        landmark_xyz_with_visibility,
        geometry_row,
        timestamps,
    )
    feature_names = temporal_feature_names()
    feature_row = features[0] if len(features) else np.full(len(feature_names), np.nan)

    feature_dict: Dict[str, Optional[float]] = {}
    for i, name in enumerate(feature_names):
        if i < len(feature_row) and np.isfinite(feature_row[i]):
            feature_dict[name] = float(feature_row[i])
        else:
            feature_dict[name] = None

    body_tilt = feature_dict.get("body_tilt_degrees")
    body_vertical = feature_dict.get("body_vertical_position")
    sudden_change = feature_dict.get("sudden_body_position_change")
    pose_visible = bool(feature_dict.get("pose_present", 0) or 0)

    experimental_label = "UNCERTAIN"
    experimental_probability_fall = 0.0
    experimental_probability_adl = 1.0
    reasons: list[str] = []

    if not pose_visible:
        experimental_label = "UNCERTAIN"
        reasons.append("No pose detected")
    else:
        fall_score = 0.0
        if body_tilt is not None and body_tilt > EXPERIMENTAL_BODY_TILT_FALL_THRESHOLD:
            fall_score += 0.5
            reasons.append(
                f"Body tilt {body_tilt:.0f}deg > {EXPERIMENTAL_BODY_TILT_FALL_THRESHOLD:.0f}deg"
            )
        if body_vertical is not None and body_vertical > EXPERIMENTAL_LOW_POSITION_THRESHOLD:
            fall_score += 0.3
            reasons.append(f"Low body position {body_vertical:.2f}")
        if sudden_change is not None and sudden_change > EXPERIMENTAL_SUDDEN_CHANGE_THRESHOLD:
            fall_score += 0.25
            reasons.append(f"Sudden body change {sudden_change:.2f}")

        experimental_probability_fall = min(fall_score, 1.0)
        experimental_probability_adl = max(1.0 - fall_score, 0.0)
        if experimental_probability_fall >= EXPERIMENTAL_FALL_SCORE_THRESHOLD:
            experimental_label = "FALL"
        else:
            experimental_label = "ADL"

    return {
        "analysis_type": "live_pose_heuristic",
        "classification_available": True,
        "experimental_label": experimental_label,
        "experimental_probability_fall": experimental_probability_fall,
        "experimental_probability_adl": experimental_probability_adl,
        "experimental_reasons": reasons,
        "pose_present": pose_visible,
        "sampled_frame_count": 1,
        "pose_detected_frames": 1 if pose_visible else 0,
        "pose_detection_rate": 1.0 if pose_visible else 0.0,
        "mean_visible_landmarks": float(np.sum(valid_mask)),
        "mean_landmark_visibility": (
            float(np.nanmean(visibility)) if np.isfinite(visibility).any() else 0.0
        ),
        "feature_names": feature_names,
        "frame_features": [feature_dict],
        "frames_returned": 1,
        "features_truncated": False,
        "source_fps": 0.0,
        "duration_seconds": 0.0,
        "source_width": int(image_bgr.shape[1]),
        "source_height": int(image_bgr.shape[0]),
        "bbox": bbox,
    }


def camera_artifact_status() -> Dict[str, bool]:
    return {
        "pose_model": POSE_MODEL_PATH.is_file(),
        "feature_report": CAMERA_REPORT_PATH.is_file(),
        "feature_dataset": (
            PROJECT_ROOT / "dataset" / "processed" / "camera" / "camera_feature_sequences.npz"
        ).is_file(),
        "visualizations": CAMERA_VISUALIZATION_DIRECTORY.is_dir(),
    }
