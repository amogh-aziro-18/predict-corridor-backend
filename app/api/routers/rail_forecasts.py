"""Rail traction load forecast API — per-TRAC Prophet / Persistence orchestration."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import db_dep
from app.api.schemas.rail_forecast import (
    RailForecastModelStatusListOut,
    RailForecastModelStatusOut,
    RailForecastReadinessOut,
    RailForecastTrainOut,
    RailTractionLoadForecastOut,
)
from app.services.rail_forecast_service import RailForecastService

router = APIRouter()


@router.get(
    "/predictions/rail/forecast/status",
    response_model=RailForecastModelStatusListOut,
)
def rail_forecast_status_all(
    db: Session = Depends(db_dep),
) -> RailForecastModelStatusListOut:
    """Model/artifact status for every Rail traction substation (TRAC-*)."""
    return RailForecastService(db).status_all()


@router.get(
    "/predictions/rail/forecast/{asset_id}/status",
    response_model=RailForecastModelStatusOut,
)
def rail_forecast_status(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> RailForecastModelStatusOut:
    """Model/artifact status for one traction substation."""
    return RailForecastService(db).status(asset_id)


@router.get(
    "/predictions/rail/forecast/{asset_id}/readiness",
    response_model=RailForecastReadinessOut,
)
def rail_forecast_readiness(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> RailForecastReadinessOut:
    """U4.13.1 data readiness for one traction substation."""
    return RailForecastService(db).readiness(asset_id)


@router.post(
    "/predictions/rail/forecast/{asset_id}/train",
    response_model=RailForecastTrainOut,
)
def train_rail_forecast(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> RailForecastTrainOut:
    """Explicit per-TRAC Prophet training (never invoked by GET forecast)."""
    return RailForecastService(db).train(asset_id)


@router.get(
    "/predictions/rail/forecast/{asset_id}",
    response_model=RailTractionLoadForecastOut,
)
def rail_traction_load_forecast(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> RailTractionLoadForecastOut:
    """
    Traction load forecast for one traction substation.

    Uses a valid Prophet artifact when available; otherwise Persistence baseline
    with ``fallback_used=True``. Does not train.
    """
    return RailForecastService(db).forecast(asset_id)
