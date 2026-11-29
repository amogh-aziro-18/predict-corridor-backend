"""Road congestion forecast API — per-segment Prophet / Persistence orchestration."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import db_dep
from app.api.schemas.road_forecast import (
    RoadCongestionForecastOut,
    RoadForecastModelStatusListOut,
    RoadForecastModelStatusOut,
    RoadForecastReadinessOut,
    RoadForecastTrainOut,
)
from app.services.road_forecast_service import RoadForecastService

router = APIRouter()


@router.get(
    "/predictions/road/forecast/status",
    response_model=RoadForecastModelStatusListOut,
)
def road_forecast_status_all(
    db: Session = Depends(db_dep),
) -> RoadForecastModelStatusListOut:
    """Model/artifact status for every Road segment."""
    return RoadForecastService(db).status_all()


@router.get(
    "/predictions/road/forecast/{asset_id}/status",
    response_model=RoadForecastModelStatusOut,
)
def road_forecast_status(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> RoadForecastModelStatusOut:
    """Model/artifact status for one Road segment."""
    return RoadForecastService(db).status(asset_id)


@router.get(
    "/predictions/road/forecast/{asset_id}/readiness",
    response_model=RoadForecastReadinessOut,
)
def road_forecast_readiness(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> RoadForecastReadinessOut:
    """R5.1 data readiness for one Road segment."""
    return RoadForecastService(db).readiness(asset_id)


@router.post(
    "/predictions/road/forecast/{asset_id}/train",
    response_model=RoadForecastTrainOut,
)
def train_road_forecast(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> RoadForecastTrainOut:
    """Explicit per-segment Prophet training (never invoked by GET forecast)."""
    return RoadForecastService(db).train(asset_id)


@router.get(
    "/predictions/road/forecast/{asset_id}",
    response_model=RoadCongestionForecastOut,
)
def road_congestion_forecast(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> RoadCongestionForecastOut:
    """
    Congestion forecast for one Road segment.

    Uses a valid Prophet artifact when available; otherwise Persistence baseline
    with ``fallback_used=True``. Does not train.
    """
    return RoadForecastService(db).forecast(asset_id)
