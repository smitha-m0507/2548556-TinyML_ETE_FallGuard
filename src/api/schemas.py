"""Typed HTTP request and response models for FallGuard."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = "FallGuard API"


class SensorArtifactStatus(BaseModel):
    tflite_model: bool
    keras_model: bool
    normalization: bool
    preprocessing_config: bool
    evaluation_report: bool
    quantisation_report: bool


class CameraArtifactStatus(BaseModel):
    pose_model: bool
    feature_report: bool
    feature_dataset: bool
    visualizations: bool


class CameraSampleResponse(BaseModel):
    sample_id: str
    name: str
    category: Literal["ADL", "FALL"]
    size_bytes: int = Field(ge=0)
    video_url: str


class ServiceStatusResponse(BaseModel):
    sensor_ready: bool
    camera_feature_extraction_ready: bool
    camera_classification_available: Literal[False] = False
    sensor_artifacts: SensorArtifactStatus
    camera_artifacts: CameraArtifactStatus


class SensorMetrics(BaseModel):
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    specificity: Optional[float] = None
    roc_auc: Optional[float] = None


class SensorModelInfoResponse(BaseModel):
    model_available: bool
    input_shape: Optional[list[int]] = None
    architecture: str
    trainable_parameters: Optional[int] = None
    keras_model_size_bytes: Optional[int] = None
    model_size_bytes: Optional[int] = None
    threshold: Optional[float] = None
    input_dtype: Optional[str] = None
    output_dtype: Optional[str] = None
    size_reduction_percent: Optional[float] = None
    metrics: SensorMetrics
    confusion_matrix: dict[str, Any] = Field(default_factory=dict)


class SensorPredictionResponse(BaseModel):
    input_name: str
    predicted_label: Literal["ADL", "FALL"]
    probability_adl: float = Field(ge=0.0, le=1.0)
    probability_fall: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    source_type: Literal["sensor_upload", "sensor_replay"]
    created_at: datetime


class ReplayPrediction(BaseModel):
    window: int
    source_rows: int
    recording_progress: float = Field(ge=0.0, le=1.0)
    predicted_label: Literal["ADL", "FALL"]
    probability_adl: float = Field(ge=0.0, le=1.0)
    probability_fall: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)


class SensorReplayResponse(BaseModel):
    input_name: str
    predictions: list[ReplayPrediction]
    note: str
    created_at: datetime


class CameraAnalysisResponse(BaseModel):
    analysis_type: Literal["pose_features_only"] = "pose_features_only"
    classification_available: Literal[False] = False
    label: Literal["UNLABELED"] = "UNLABELED"
    sampled_frame_count: int = Field(ge=0)
    pose_detected_frames: int = Field(ge=0)
    pose_detection_rate: float = Field(ge=0.0, le=1.0)
    mean_visible_landmarks: float = Field(ge=0.0)
    mean_landmark_visibility: float = Field(ge=0.0, le=1.0)
    source_fps: float = Field(ge=0.0)
    duration_seconds: float = Field(ge=0.0)
    source_width: int = Field(default=0, ge=0)
    source_height: int = Field(default=0, ge=0)
    feature_names: list[str]
    frames_returned: int = Field(ge=0)
    features_truncated: bool
    frame_features: list[list[Optional[float]]]


class CameraLiveAnalysisResponse(BaseModel):
    analysis_type: Literal["live_pose_heuristic"] = "live_pose_heuristic"
    classification_available: Literal[True] = True
    experimental_label: Literal["ADL", "FALL", "UNCERTAIN"]
    experimental_probability_fall: float = Field(ge=0.0, le=1.0)
    experimental_probability_adl: float = Field(ge=0.0, le=1.0)
    experimental_reasons: list[str] = Field(default_factory=list)
    pose_present: bool
    sampled_frame_count: int = Field(ge=0)
    pose_detected_frames: int = Field(ge=0)
    pose_detection_rate: float = Field(ge=0.0, le=1.0)
    mean_visible_landmarks: float = Field(ge=0.0)
    mean_landmark_visibility: float = Field(ge=0.0, le=1.0)
    source_fps: float = Field(ge=0.0)
    duration_seconds: float = Field(ge=0.0)
    source_width: int = Field(default=0, ge=0)
    source_height: int = Field(default=0, ge=0)
    feature_names: list[str]
    frames_returned: int = Field(ge=0)
    features_truncated: bool
    frame_features: list[dict[str, Optional[float]]]
    bbox: Optional[list[float]] = None


class PredictionHistoryResponse(BaseModel):
    entries: list[SensorPredictionResponse]
    count: int = Field(ge=0)


class ClearHistoryResponse(BaseModel):
    deleted_count: int = Field(ge=0)
    message: str = "Prediction history cleared."
