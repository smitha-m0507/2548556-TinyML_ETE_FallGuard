"""FastAPI application factory and backend entry point."""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.config import Settings, settings
from src.api.history import PredictionHistory
from src.api.routes import camera, health, history, models, sensor, status
from src.api.services import ApiServices


def create_app(
    app_settings: Optional[Settings] = None,
    services: Optional[ApiServices] = None,
    prediction_history: Optional[PredictionHistory] = None,
) -> FastAPI:
    """Build an isolated app instance for local service or API tests."""
    resolved_settings = app_settings or settings
    application = FastAPI(
        title="FallGuard API",
        description=(
            "Research backend for recording-level sensor inference and "
            "experimental camera pose-feature extraction."
        ),
        version="1.0.0",
    )
    application.state.settings = resolved_settings
    application.state.services = services or ApiServices()
    application.state.history = prediction_history or PredictionHistory(
        limit=resolved_settings.history_limit
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )
    application.include_router(health.router)
    application.include_router(sensor.router)
    application.include_router(camera.router)
    application.include_router(models.router)
    application.include_router(history.router)
    application.include_router(status.router)
    return application


app = create_app()
