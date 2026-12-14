"""Sensor upload inference and recording replay endpoints."""

from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from src.api.schemas import (
    ReplayPrediction,
    SensorPredictionResponse,
    SensorReplayResponse,
)
from src.api.uploads import (
    EmptyUpload,
    UploadTooLarge,
    UnsupportedUpload,
    remove_temporary_file,
    save_upload_to_temporary_file,
)
from src.app.sensor_service import SensorInferenceError


LOGGER = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/sensor", tags=["sensor"])
CSV_EXTENSIONS = {".csv"}


def _save_sensor_upload(request: Request, upload: UploadFile) -> tuple[Path, str]:
    try:
        return save_upload_to_temporary_file(
            upload.file,
            upload.filename,
            CSV_EXTENSIONS,
            request.app.state.settings.max_upload_bytes,
        )
    except UnsupportedUpload as error:
        raise HTTPException(status_code=415, detail=str(error)) from None
    except UploadTooLarge as error:
        raise HTTPException(status_code=413, detail=str(error)) from None
    except EmptyUpload as error:
        raise HTTPException(status_code=422, detail=str(error)) from None


@router.post("/predict", response_model=SensorPredictionResponse)
def predict_sensor(
    request: Request,
    file: UploadFile = File(...),
) -> SensorPredictionResponse:
    temporary_path, input_name = _save_sensor_upload(request, file)
    try:
        result: dict[str, Any] = request.app.state.services.predict_sensor_csv(
            temporary_path
        )
    except (ValueError, UnicodeError):
        raise HTTPException(
            status_code=422,
            detail="Sensor CSV is invalid or cannot be preprocessed.",
        ) from None
    except (FileNotFoundError, SensorInferenceError):
        raise HTTPException(
            status_code=503,
            detail="Sensor inference is unavailable because required artifacts are not ready.",
        ) from None
    except Exception:
        LOGGER.exception("Sensor inference failed.")
        raise HTTPException(
            status_code=500,
            detail="Sensor inference failed.",
        ) from None
    finally:
        remove_temporary_file(temporary_path)

    created_at = datetime.now(timezone.utc)
    entry = request.app.state.history.add(
        input_name=input_name,
        predicted_label=str(result["predicted_label"]),
        probability_fall=float(result["probability_fall"]),
        probability_adl=float(result["probability_adl"]),
        threshold=float(result["threshold"]),
        source_type="sensor_upload",
    )
    entry["created_at"] = created_at
    return SensorPredictionResponse(**entry)


@router.post("/replay", response_model=SensorReplayResponse)
def replay_sensor(
    request: Request,
    file: UploadFile = File(...),
    windows: int = Query(default=10, ge=1, le=20),
) -> SensorReplayResponse:
    temporary_path, input_name = _save_sensor_upload(request, file)
    try:
        history: list[dict[str, Any]]
        history, _ = request.app.state.services.replay_sensor_csv(
            temporary_path,
            window_count=windows,
        )
    except (ValueError, UnicodeError, SensorInferenceError):
        raise HTTPException(
            status_code=422,
            detail="Recording cannot be replayed; check that it contains a supported UMAFall recording.",
        ) from None
    except (FileNotFoundError,):
        raise HTTPException(
            status_code=503,
            detail="Sensor inference is unavailable because required artifacts are not ready.",
        ) from None
    except Exception:
        LOGGER.exception("Sensor replay failed.")
        raise HTTPException(status_code=500, detail="Sensor replay failed.") from None
    finally:
        remove_temporary_file(temporary_path)

    predictions = [
        ReplayPrediction(
            window=int(item["window"]),
            source_rows=int(item["source_rows"]),
            recording_progress=float(item["recording_progress"]),
            predicted_label=str(item["predicted_label"]),
            probability_adl=float(item["probability_adl"]),
            probability_fall=float(item["probability_fall"]),
            threshold=float(item["threshold"]),
        )
        for item in history
    ]
    if predictions:
        latest = predictions[-1]
        request.app.state.history.add(
            input_name=input_name,
            predicted_label=latest.predicted_label,
            probability_fall=latest.probability_fall,
            probability_adl=latest.probability_adl,
            threshold=latest.threshold,
            source_type="sensor_replay",
        )
    return SensorReplayResponse(
        input_name=input_name,
        predictions=predictions,
        note=(
            "The sensor model was trained on complete recordings. "
            "Intermediate replay-prefix scores are exploratory; the final "
            "full-recording score matches the training granularity."
        ),
        created_at=datetime.now(timezone.utc),
    )
