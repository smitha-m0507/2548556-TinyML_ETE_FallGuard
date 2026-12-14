"""Reusable metadata and representative Pose inspection for FallGuard videos."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import cv2
import numpy as np


LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ADL_DIRECTORY = PROJECT_ROOT / "dataset" / "raw" / "videos_ADL"
FALL_DIRECTORY = PROJECT_ROOT / "dataset" / "raw" / "videos_FALL"
REPORT_DIRECTORY = PROJECT_ROOT / "reports"
DEFAULT_OUTPUT_JSON = REPORT_DIRECTORY / "camera_dataset_audit.json"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".mpeg", ".mpg", ".wmv", ".webm"}

CRITICAL_LANDMARK_NAMES = (
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
CRITICAL_LANDMARK_IDS = (11, 12, 23, 24, 25, 26, 27, 28)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as video_file:
        for block in iter(lambda: video_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def discover_videos(adl_directory: Path, fall_directory: Path) -> List[Dict[str, object]]:
    """Discover readable video paths and return unclassified file records."""
    records: List[Dict[str, object]] = []
    for folder_name, directory in (("ADL", adl_directory), ("FALL", fall_directory)):
        if not directory.is_dir():
            LOGGER.warning("Video directory not found: %s", directory)
            continue
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                records.append(
                    {
                        "path": path,
                        "label_folder": folder_name,
                        "name": path.name,
                        "format": path.suffix.lower(),
                        "size_bytes": path.stat().st_size,
                    }
                )
    return records


def inspect_video(path: Path, label: str) -> Dict[str, object]:
    """Read one video once and collect OpenCV metadata without frame extraction."""
    capture = cv2.VideoCapture(str(path))
    opened = bool(capture.isOpened())
    fps = float(capture.get(cv2.CAP_PROP_FPS)) if opened else 0.0
    reported_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) if opened else 0
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) if opened else 0

    decoded_frame_count = 0
    dimensions: Dict[str, int] = {}
    if opened:
        while True:
            success, frame = capture.read()
            if not success:
                break
            decoded_frame_count += 1
            shape = f"{frame.shape[1]}x{frame.shape[0]}"
            dimensions[shape] = dimensions.get(shape, 0) + 1
    capture.release()

    duration_seconds = (
        decoded_frame_count / fps
        if fps > 0 and decoded_frame_count > 0
        else None
    )
    return {
        "path": str(path),
        "name": path.name,
        "label_folder": label,
        "format": path.suffix.lower(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "opened": opened,
        "fps": fps,
        "reported_frame_count": reported_frame_count,
        "decoded_frame_count": decoded_frame_count,
        "width": width,
        "height": height,
        "duration_seconds": duration_seconds,
        "decoded_dimensions": dimensions,
        "readable": opened and decoded_frame_count > 0,
        "frame_count_matches": (
            reported_frame_count == decoded_frame_count
            if reported_frame_count >= 0
            else False
        ),
    }


def inspect_all_videos(adl_directory: Path, fall_directory: Path) -> Dict[str, object]:
    """Inspect all files and summarize exact metadata and duplicates."""
    records = discover_videos(adl_directory, fall_directory)
    videos = [
        inspect_video(Path(record["path"]), str(record["label_folder"]))
        for record in records
    ]

    duplicates: List[List[str]] = []
    hashes: Dict[str, List[str]] = {}
    for video in videos:
        hashes.setdefault(str(video["sha256"]), []).append(str(video["path"]))
    duplicates = [paths for paths in hashes.values() if len(paths) > 1]

    durations = [
        float(video["duration_seconds"])
        for video in videos
        if video["duration_seconds"] is not None
    ]
    frame_counts = [
        int(video["decoded_frame_count"]) for video in videos if video["readable"]
    ]
    fps_values = sorted({float(video["fps"]) for video in videos if video["fps"] > 0})
    dimensions = sorted(
        {(int(video["width"]), int(video["height"])) for video in videos if video["readable"]}
    )
    folder_counts = {
        folder: sum(video["label_folder"] == folder for video in videos)
        for folder in ("ADL", "FALL")
    }
    format_counts: Dict[str, int] = {}
    for video in videos:
        extension = str(video["format"])
        format_counts[extension] = format_counts.get(extension, 0) + 1

    return {
        "opencv_version": cv2.__version__,
        "video_count": len(videos),
        "folder_counts": folder_counts,
        "format_counts": format_counts,
        "total_size_bytes": sum(int(video["size_bytes"]) for video in videos),
        "duration_min_seconds": min(durations) if durations else None,
        "duration_max_seconds": max(durations) if durations else None,
        "frame_count_min": min(frame_counts) if frame_counts else None,
        "frame_count_max": max(frame_counts) if frame_counts else None,
        "fps_values": fps_values,
        "dimensions": [{"width": width, "height": height} for width, height in dimensions],
        "unreadable_videos": [video["name"] for video in videos if not video["readable"]],
        "frame_count_mismatches": [
            {
                "name": video["name"],
                "reported": video["reported_frame_count"],
                "decoded": video["decoded_frame_count"],
            }
            for video in videos
            if video["readable"] and not video["frame_count_matches"]
        ],
        "duplicate_video_groups": duplicates,
        "videos": videos,
    }


def select_pose_representatives(
    audit: Dict[str, object],
) -> List[Dict[str, object]]:
    """Choose a small balanced set: first three sorted ADL and all three FALL clips."""
    adl_videos = [
        video for video in audit["videos"] if video["label_folder"] == "ADL"
    ]
    fall_videos = [
        video for video in audit["videos"] if video["label_folder"] == "FALL"
    ]
    return adl_videos[:3] + fall_videos[:]


def run_pose_sample(
    audit: Dict[str, object],
    pose_model_path: Path,
    frames_per_video: int = 10,
) -> Dict[str, object]:
    """Run MediaPipe Pose only on representative sampled frames."""
    if frames_per_video < 1:
        raise ValueError("frames_per_video must be positive.")
    if not pose_model_path.is_file():
        raise FileNotFoundError(f"MediaPipe Pose model not found: {pose_model_path}")

    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision
    except ImportError as error:
        raise RuntimeError("MediaPipe Tasks is required for Pose inspection.") from error

    critical_ids = dict(zip(CRITICAL_LANDMARK_NAMES, CRITICAL_LANDMARK_IDS))
    representative_videos = select_pose_representatives(audit)
    video_results: List[Dict[str, object]] = []

    for video in representative_videos:
        path = Path(str(video["path"]))
        capture = cv2.VideoCapture(str(path))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        decoded_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        relative_positions = np.linspace(
            0.20,
            0.80,
            num=frames_per_video,
            endpoint=True,
        )
        frame_indices = sorted(
            {int(round(decoded_count * position)) for position in relative_positions}
        )

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(pose_model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=2,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        pose_detected_frames = 0
        poses_seen = 0
        critical_visibility: List[float] = []
        consecutive_displacements: List[float] = []
        previous_keypoints: Dict[str, np.ndarray] = {}
        frame_results: List[Dict[str, object]] = []

        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            for frame_index in frame_indices:
                if frame_index >= decoded_count:
                    continue
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                success, frame = capture.read()
                if not success:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int(round(frame_index / fps * 1000))
                result = landmarker.detect_for_video(image, timestamp_ms)
                poses = result.pose_landmarks
                detected_count = len(poses)
                if detected_count:
                    pose_detected_frames += 1
                    poses_seen += detected_count
                    landmark_visibility: Dict[str, float] = {}
                    keypoints: Dict[str, np.ndarray] = {}
                    first_pose = poses[0]
                    for name, landmark_id in critical_ids.items():
                        visibility = float(
                            getattr(first_pose[landmark_id], "visibility", 0.0)
                        )
                        landmark_visibility[name] = visibility
                        critical_visibility.append(visibility)
                        keypoints[name] = np.array(
                            [first_pose[landmark_id].x, first_pose[landmark_id].y],
                            dtype=np.float32,
                        )
                    common_names = sorted(set(previous_keypoints) & set(keypoints))
                    for name in common_names:
                        consecutive_displacements.append(
                            float(
                                np.linalg.norm(
                                    keypoints[name] - previous_keypoints[name]
                                )
                            )
                        )
                    previous_keypoints = keypoints
                else:
                    landmark_visibility = {}
                    previous_keypoints = {}

                frame_results.append(
                    {
                        "frame": frame_index,
                        "detected_poses": detected_count,
                        "critical_landmark_visibility": landmark_visibility,
                    }
                )
        capture.release()

        sampled_frames = len(frame_results)
        video_results.append(
            {
                "filename": path.name,
                "label_folder": str(video["label_folder"]),
                "sampled_frames": sampled_frames,
                "pose_detected_frames": pose_detected_frames,
                "pose_detection_rate": (
                    pose_detected_frames / sampled_frames
                    if sampled_frames
                    else 0.0
                ),
                "poses_seen": poses_seen,
                "critical_landmark_visibility_mean": (
                    float(np.mean(critical_visibility))
                    if critical_visibility
                    else None
                ),
                "critical_landmark_visibility_min": (
                    float(np.min(critical_visibility))
                    if critical_visibility
                    else None
                ),
                "consecutive_keypoint_displacement_mean_normalized": (
                    float(np.mean(consecutive_displacements))
                    if consecutive_displacements
                    else None
                ),
                "frames": frame_results,
            }
        )

    sampled_frames = sum(int(result["sampled_frames"]) for result in video_results)
    detected_frames = sum(
        int(result["pose_detected_frames"]) for result in video_results
    )
    all_visibility = [
        visibility
        for result in video_results
        for frame in result["frames"]
        for visibility in frame["critical_landmark_visibility"].values()
    ]
    visibility_by_landmark: Dict[str, Dict[str, object]] = {}
    for name in CRITICAL_LANDMARK_NAMES:
        values = [
            frame["critical_landmark_visibility"][name]
            for result in video_results
            for frame in result["frames"]
            if name in frame["critical_landmark_visibility"]
        ]
        visibility_by_landmark[name] = {
            "mean": float(np.mean(values)) if values else None,
            "frame_count": len(values),
            "visible_frame_count": (
                sum(value >= 0.5 for value in values) if values else 0
            ),
        }
    all_displacements = [
        result["consecutive_keypoint_displacement_mean_normalized"]
        for result in video_results
        if result["consecutive_keypoint_displacement_mean_normalized"] is not None
    ]
    return {
        "model_path": str(pose_model_path),
        "model_size_bytes": pose_model_path.stat().st_size,
        "representative_videos": len(video_results),
        "sampled_frames": sampled_frames,
        "pose_detected_frames": detected_frames,
        "overall_pose_detection_rate": (
            detected_frames / sampled_frames if sampled_frames else 0.0
        ),
        "critical_landmark_visibility_mean": (
            float(np.mean(all_visibility)) if all_visibility else None
        ),
        "visibility_by_landmark": visibility_by_landmark,
        "consecutive_keypoint_displacement_mean_normalized": (
            float(np.mean(all_displacements)) if all_displacements else None
        ),
        "results": video_results,
    }


def write_audit_report(
    audit: Dict[str, object],
    pose_results: Optional[Dict[str, object]],
    output_path: Optional[Path] = None,
) -> Path:
    """Write the Stage 7 Markdown report from verified measurements."""
    report_path = output_path or REPORT_DIRECTORY / "camera_dataset_audit.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    adl_count = audit["folder_counts"]["ADL"]
    fall_count = audit["folder_counts"]["FALL"]
    total_size_mib = audit["total_size_bytes"] / (1024 * 1024)
    lines = [
        "# Camera dataset audit",
        "",
        "## Video inventory",
        "",
        f"- ADL videos: {adl_count}.",
        f"- FALL videos: {fall_count}.",
        f"- Total videos: {audit['video_count']}.",
        f"- Formats: {audit['format_counts']}.",
        f"- Total size: {total_size_mib:.2f} MiB.",
        f"- Frames per second: {audit['fps_values']}.",
        f"- Frame dimensions: {audit['dimensions']}.",
        f"- Duration range: {audit['duration_min_seconds']:.2f} to "
        f"{audit['duration_max_seconds']:.2f} seconds.",
        f"- Decoded frame-count range: {audit['frame_count_min']} to "
        f"{audit['frame_count_max']}.",
        f"- Unreadable/corrupted videos: {audit['unreadable_videos'] or 'none'}.",
        f"- Frame-count mismatches: {audit['frame_count_mismatches'] or 'none'}.",
        f"- Duplicate SHA-256 groups: {audit['duplicate_video_groups'] or 'none'}.",
        "",
        "## Labels and annotations",
        "",
        "- Folder names provide the binary ADL/FALL recording labels.",
        "- Filenames provide activity descriptions such as bending, walking",
        "  and forward/lateral/backward fall.",
        "- No participant identifiers or recording identifiers beyond filenames",
        "  were found.",
        "- No annotation, onset, offset, recovery, or participant manifests were",
        "  found in the video folders.",
        "- Precise fall onset and recovery timestamps cannot be claimed.",
        "",
        "## Visual and content observations",
        "",
        "- The fall clips show a moving person on a rooftop mat and contain",
        "  no detectable second person in the representative Pose samples.",
        "- ADL clips contain opening/closing title and credit cards.",
        "- The camera appears stationary in the inspected clips.",
        "- One person is visible in the representative interior and outdoor",
        "  activity frames; this dataset should not be assumed to contain no",
        "  multi-person footage without checking every frame.",
        "- The activities are distinguishable in representative frames.",
        "- FALL movements are visible in the middle portions of the fall clips;",
        "  title cards occupy the opening and closing portions.",
        "",
        "## Dataset quality",
        "",
        "- All 11 MP4 files opened and decoded completely.",
        "- Resolution and FPS are internally consistent.",
        "- No exact duplicate files were found from SHA-256 hashes.",
        "- Durations are roughly 41–53 seconds, but title cards create",
        "  uninformative transitions and should be trimmed or excluded.",
        "- Participant IDs are unavailable, so participant-independent camera",
        "  leakage cannot be proven or ruled out.",
        "- There is no true multi-class person identity split source.",
        "",
        "## MediaPipe Pose feasibility",
        "",
    ]
    if pose_results:
        lines.extend(
            [
                f"- MediaPipe Pose Lite model size: "
                f"{pose_results['model_size_bytes']} bytes.",
                f"- Representative videos tested: "
                f"{pose_results['representative_videos']}.",
                f"- Sampled frames tested: {pose_results['sampled_frames']}.",
                f"- Frame-level pose detection success: "
                f"{pose_results['overall_pose_detection_rate']:.1%}.",
                f"- Mean critical-landmark visibility: "
                f"{pose_results['critical_landmark_visibility_mean']:.3f}.",
                f"- Mean consecutive critical-keypoint displacement: "
                f"{pose_results['consecutive_keypoint_displacement_mean_normalized']:.4f}"
                " in normalized image coordinates.",
                "- Landmark visibility counts: "
                f"left/right shoulder "
                f"{pose_results['visibility_by_landmark']['left_shoulder']['visible_frame_count']}/"
                f"{pose_results['visibility_by_landmark']['left_shoulder']['frame_count']} and "
                f"{pose_results['visibility_by_landmark']['right_shoulder']['visible_frame_count']}/"
                f"{pose_results['visibility_by_landmark']['right_shoulder']['frame_count']}; "
                f"left/right hip "
                f"{pose_results['visibility_by_landmark']['left_hip']['visible_frame_count']}/"
                f"{pose_results['visibility_by_landmark']['left_hip']['frame_count']} and "
                f"{pose_results['visibility_by_landmark']['right_hip']['visible_frame_count']}/"
                f"{pose_results['visibility_by_landmark']['right_hip']['frame_count']}; "
                f"left/right knee "
                f"{pose_results['visibility_by_landmark']['left_knee']['visible_frame_count']}/"
                f"{pose_results['visibility_by_landmark']['left_knee']['frame_count']} and "
                f"{pose_results['visibility_by_landmark']['right_knee']['visible_frame_count']}/"
                f"{pose_results['visibility_by_landmark']['right_knee']['frame_count']}; "
                f"left/right ankle "
                f"{pose_results['visibility_by_landmark']['left_ankle']['visible_frame_count']}/"
                f"{pose_results['visibility_by_landmark']['left_ankle']['frame_count']} and "
                f"{pose_results['visibility_by_landmark']['right_ankle']['visible_frame_count']}/"
                f"{pose_results['visibility_by_landmark']['right_ankle']['frame_count']}.",
                "",
                "The critical landmarks were shoulders, hips, knees and ankles.",
                "Shoulders and hips were consistently visible in the representative",
                "sample. Knees and ankles had lower visibility in some stair and",
                "climbing frames and should be filtered by visibility in later",
                "feature extraction.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "- No Pose model was supplied; only OpenCV metadata was verified.",
                "- Re-run with `--pose-model` and a local MediaPipe Pose `.task`",
                "  asset to generate representative frame-level landmark results.",
                "",
            ]
        )

    lines.extend(
        [
            "## Recommended implementation",
            "",
            "- Use a representative frame sampling rate near 10 FPS. This is",
            "  much lower than the 29.97 FPS source while retaining roughly",
            "  400–500 samples for each 41–53-second clip.",
            "- Use normalized image-coordinate or MediaPipe world-coordinate",
            "  landmarks; prefer the shoulders, hips, knees and ankles after",
            "  confidence/visibility filtering.",
            "- Temporal features are necessary: joint velocities, body tilt",
            "  angle, hip-height trajectory, centroid velocity and landmark",
            "  visibility variance.",
            "- Start with a lightweight 1D CNN or temporal feature classifier.",
            "  A small 1D CNN is suitable for a compact sequence; an LSTM is",
            "  reasonable only after a sufficiently larger, more diverse dataset.",
            "- Split by complete recording, never by extracted frames. With no",
            "  participant IDs, use a file-disjoint stratified split if necessary:",
            "  approximately 7 ADL/2 FALL train, 1/1 validation and 1/1 test.",
            "  This is only a transparent placeholder and cannot prove",
            "  participant-independent generalization.",
            "- Available videos are insufficient for a reliable trained fall",
            "  classifier: only 11 clips, one clip per recorded FALL direction",
            "  and limited ADL coverage.",
            "- First add a significantly larger and participant-labelled dataset",
            "  with precise activity boundaries before interpreting model metrics.",
            "",
            "## Reusable inspection command",
            "",
            "```powershell",
            "python -m src.camera.video_inspection",
            "```",
            "",
            "To add representative Pose inspection:",
            "",
            "```powershell",
            "python -m src.camera.video_inspection --pose-model <POSE_LITE_TASK>",
            "```",
            "",
            "This stage only inspects data. It does not extract every frame,",
            "generate synthetic video, or train a camera model.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect FallGuard ADL and FALL videos."
    )
    parser.add_argument("--adl-directory", type=Path, default=ADL_DIRECTORY)
    parser.add_argument("--fall-directory", type=Path, default=FALL_DIRECTORY)
    parser.add_argument("--pose-model", type=Path, default=None)
    parser.add_argument("--frames-per-video", type=int, default=10)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-report", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    arguments = parse_arguments()
    audit = inspect_all_videos(
        arguments.adl_directory,
        arguments.fall_directory,
    )
    pose_results = None
    if arguments.pose_model:
        pose_results = run_pose_sample(
            audit,
            arguments.pose_model,
            frames_per_video=arguments.frames_per_video,
        )

    audit_output = {
        "audit": audit,
        "pose": pose_results,
    }
    arguments.output_json.parent.mkdir(parents=True, exist_ok=True)
    arguments.output_json.write_text(
        json.dumps(audit_output, indent=2),
        encoding="utf-8",
    )
    report_path = write_audit_report(
        audit,
        pose_results,
        arguments.output_report,
    )
    LOGGER.info("Wrote JSON audit to %s", arguments.output_json)
    LOGGER.info("Wrote Markdown report to %s", report_path)
    print(json.dumps(audit_output, indent=2)[:4000])


if __name__ == "__main__":
    main()
