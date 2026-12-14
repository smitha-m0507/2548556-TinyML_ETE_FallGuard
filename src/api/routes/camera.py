"""Experimental camera pose-feature analysis endpoint."""

import hashlib
import logging
import mimetypes
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from src.api.schemas import (
    CameraAnalysisResponse,
    CameraLiveAnalysisResponse,
    CameraSampleResponse,
)
from src.camera.video_inspection import ADL_DIRECTORY, FALL_DIRECTORY, discover_videos
from src.api.uploads import (
    EmptyUpload,
    UploadTooLarge,
    UnsupportedUpload,
    remove_temporary_file,
    save_upload_to_temporary_file,
)


LOGGER = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/camera", tags=["camera"])
VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".mpeg",
    ".mpg",
    ".wmv",
    ".webm",
}
FEATURE_PREVIEW_LIMIT = 300


def _json_number(value: Any) -> Optional[float]:
    number = float(value)
    return number if np.isfinite(number) else None


def _camera_sample_records() -> list[dict[str, Any]]:
    records = discover_videos(ADL_DIRECTORY, FALL_DIRECTORY)
    samples = []
    for record in records:
        path = Path(str(record["path"])).resolve()
        category = str(record["label_folder"])
        root = ADL_DIRECTORY if category == "ADL" else FALL_DIRECTORY
        relative_name = path.relative_to(root.resolve()).as_posix()
        sample_id = hashlib.sha256(
            f"{category}/{relative_name}".encode("utf-8")
        ).hexdigest()[:16]
        samples.append(
            {
                "sample_id": sample_id,
                "name": path.name,
                "category": category,
                "size_bytes": int(record["size_bytes"]),
                "path": path,
            }
        )
    return samples


@router.get("/samples", response_model=list[CameraSampleResponse])
def list_camera_samples() -> list[CameraSampleResponse]:
    """List demo videos found under the known ADL/FALL dataset folders."""
    return [
        CameraSampleResponse(
            sample_id=str(sample["sample_id"]),
            name=str(sample["name"]),
            category=str(sample["category"]),
            size_bytes=int(sample["size_bytes"]),
            video_url=f"/api/v1/camera/samples/{sample['sample_id']}/video",
        )
        for sample in _camera_sample_records()
    ]


@router.get("/samples/{sample_id}/video")
def get_camera_sample_video(sample_id: str) -> FileResponse:
    """Serve a bundled demo video by opaque ID, never by a supplied filesystem path."""
    sample = next(
        (item for item in _camera_sample_records() if item["sample_id"] == sample_id),
        None,
    )
    if sample is None:
        raise HTTPException(status_code=404, detail="Camera sample video was not found.")
    path = Path(sample["path"])
    return FileResponse(
        path,
        media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
        filename=path.name,
        content_disposition_type="inline",
    )


@router.post("/analyze", response_model=CameraAnalysisResponse)
def analyze_camera(
    request: Request,
    file: UploadFile = File(...),
) -> CameraAnalysisResponse:
    try:
        temporary_path, _ = save_upload_to_temporary_file(
            file.file,
            file.filename,
            VIDEO_EXTENSIONS,
            request.app.state.settings.max_upload_bytes,
        )
    except UnsupportedUpload as error:
        raise HTTPException(status_code=415, detail=str(error)) from None
    except UploadTooLarge as error:
        raise HTTPException(status_code=413, detail=str(error)) from None
    except EmptyUpload as error:
        raise HTTPException(status_code=422, detail=str(error)) from None

    try:
        result: dict[str, Any] = request.app.state.services.analyze_camera_video(
            temporary_path
        )
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Camera pose model or required artifacts are unavailable.",
        ) from None
    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="Camera analysis dependencies are unavailable.",
        ) from None
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="Video could not be decoded or contained no sampleable frames.",
        ) from None
    except Exception:
        LOGGER.exception("Camera feature extraction failed.")
        raise HTTPException(
            status_code=500,
            detail="Camera feature extraction failed.",
        ) from None
    finally:
        remove_temporary_file(temporary_path)

    features = np.asarray(result["frame_features"], dtype=np.float32)
    feature_names = [str(name) for name in result["feature_names"]]
    preview = features[:FEATURE_PREVIEW_LIMIT]
    return CameraAnalysisResponse(
        sampled_frame_count=int(result["sampled_frame_count"]),
        pose_detected_frames=int(result["pose_detected_frames"]),
        pose_detection_rate=float(result["pose_detection_rate"]),
        mean_visible_landmarks=float(result["mean_visible_landmarks"]),
        mean_landmark_visibility=float(result["mean_landmark_visibility"]),
        source_fps=float(result["source_fps"]),
        duration_seconds=float(result["duration_seconds"]),
        source_width=int(result.get("source_width", 0)),
        source_height=int(result.get("source_height", 0)),
        feature_names=feature_names,
        frames_returned=len(preview),
        features_truncated=len(features) > FEATURE_PREVIEW_LIMIT,
        frame_features=[
            [_json_number(value) for value in feature_row]
            for feature_row in preview
        ],
    )


@router.post("/live-analyze", response_model=CameraLiveAnalysisResponse)
def analyze_camera_live(
    request: Request,
    file: UploadFile = File(...),
) -> CameraLiveAnalysisResponse:
    """Analyze a single live camera frame with MediaPipe Pose + experimental heuristic."""
    contents = file.file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(status_code=422, detail="Could not decode the uploaded image.")

    try:
        result: dict[str, Any] = request.app.state.services.analyze_camera_live_frame(
            image_bgr
        )
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Camera pose model is unavailable.",
        ) from None
    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="Camera analysis dependencies are unavailable.",
        ) from None
    except Exception:
        LOGGER.exception("Live camera analysis failed.")
        raise HTTPException(
            status_code=500,
            detail="Live camera analysis failed.",
        ) from None

    return CameraLiveAnalysisResponse(
        experimental_label=str(result["experimental_label"]),
        experimental_probability_fall=float(
            result["experimental_probability_fall"]
        ),
        experimental_probability_adl=float(
            result["experimental_probability_adl"]
        ),
        experimental_reasons=[str(r) for r in result.get("experimental_reasons", [])],
        pose_present=bool(result["pose_present"]),
        sampled_frame_count=int(result["sampled_frame_count"]),
        pose_detected_frames=int(result["pose_detected_frames"]),
        pose_detection_rate=float(result["pose_detection_rate"]),
        mean_visible_landmarks=float(result["mean_visible_landmarks"]),
        mean_landmark_visibility=float(result["mean_landmark_visibility"]),
        source_fps=float(result["source_fps"]),
        duration_seconds=float(result["duration_seconds"]),
        source_width=int(result.get("source_width", 0)),
        source_height=int(result.get("source_height", 0)),
        feature_names=[str(n) for n in result["feature_names"]],
        frames_returned=int(result["frames_returned"]),
        features_truncated=bool(result["features_truncated"]),
        frame_features=[{k: v for k, v in row.items()} for row in result["frame_features"]],
        bbox=result.get("bbox"),
    )
