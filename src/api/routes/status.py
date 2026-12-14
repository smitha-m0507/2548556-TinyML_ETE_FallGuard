"""Backend readiness and artifact availability endpoints."""

from fastapi import APIRouter, Request

from src.api.schemas import ServiceStatusResponse


router = APIRouter(prefix="/api/v1", tags=["status"])


@router.get("/status", response_model=ServiceStatusResponse)
def status(request: Request) -> ServiceStatusResponse:
    return request.app.state.services.status()
