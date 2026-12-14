"""Artifact-derived model metadata endpoint."""

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from src.api.schemas import SensorMetrics, SensorModelInfoResponse


router = APIRouter(prefix="/api/v1/models", tags=["models"])
LOGGER = logging.getLogger(__name__)


@router.get("/sensor", response_model=SensorModelInfoResponse)
def sensor_model_info(request: Request) -> SensorModelInfoResponse:
    try:
        info: dict[str, Any] = request.app.state.services.sensor_model_info()
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Sensor model or evaluation artifacts are unavailable.",
        ) from None
    except Exception:
        LOGGER.exception("Sensor model metadata could not be loaded.")
        raise HTTPException(
            status_code=503,
            detail="Sensor model information is currently unavailable.",
        ) from None

    quantisation = info.get("quantisation", {})
    status = request.app.state.services.status()
    return SensorModelInfoResponse(
        model_available=status["sensor_artifacts"]["tflite_model"],
        input_shape=info.get("input_shape"),
        architecture=str(info["architecture"]),
        trainable_parameters=info.get("trainable_parameters"),
        keras_model_size_bytes=info.get("keras_model_size_bytes"),
        model_size_bytes=info.get("model_size_bytes"),
        threshold=quantisation.get("threshold"),
        input_dtype=quantisation.get("input_dtype"),
        output_dtype=quantisation.get("output_dtype"),
        size_reduction_percent=quantisation.get("size_reduction_percent"),
        metrics=SensorMetrics(**info.get("metrics", {})),
        confusion_matrix=info.get("confusion_matrix", {}),
    )
