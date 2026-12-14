"""Read and clear process-local sensor prediction history."""

from fastapi import APIRouter, Query, Request

from src.api.schemas import (
    ClearHistoryResponse,
    PredictionHistoryResponse,
    SensorPredictionResponse,
)


router = APIRouter(prefix="/api/v1/history", tags=["history"])


@router.get("", response_model=PredictionHistoryResponse)
def get_history(
    request: Request,
    limit: int = Query(default=100, ge=1, le=500),
) -> PredictionHistoryResponse:
    entries = request.app.state.history.list_recent(limit)
    return PredictionHistoryResponse(
        entries=[SensorPredictionResponse(**entry) for entry in entries],
        count=len(entries),
    )


@router.delete("", response_model=ClearHistoryResponse)
def clear_history(request: Request) -> ClearHistoryResponse:
    deleted_count = request.app.state.history.clear()
    return ClearHistoryResponse(deleted_count=deleted_count)
