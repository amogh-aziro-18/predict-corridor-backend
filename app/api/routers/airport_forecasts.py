"""Airport terminal HVAC load forecast API — per-TRM Prophet / Persistence orchestration."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import db_dep
from app.api.schemas.airport_forecast import (
    AirportForecastModelStatusListOut,
    AirportForecastModelStatusOut,
    AirportForecastReadinessOut,
    AirportForecastTrainOut,
    AirportHvacLoadForecastOut,
)
from app.services.airport_forecast_service import AirportForecastService

router = APIRouter()


@router.get(
    "/predictions/airport/forecast/status",
    response_model=AirportForecastModelStatusListOut,
)
def airport_forecast_status_all(
    db: Session = Depends(db_dep),
) -> AirportForecastModelStatusListOut:
    """Model/artifact status for every Airport terminal HVAC asset."""
    return AirportForecastService(db).status_all()


@router.get(
    "/predictions/airport/forecast/{asset_id}/status",
    response_model=AirportForecastModelStatusOut,
)
def airport_forecast_status(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> AirportForecastModelStatusOut:
    """Model/artifact status for one terminal HVAC asset."""
    return AirportForecastService(db).status(asset_id)


@router.get(
    "/predictions/airport/forecast/{asset_id}/readiness",
    response_model=AirportForecastReadinessOut,
)
def airport_forecast_readiness(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> AirportForecastReadinessOut:
    """U1.13.1 data readiness for one terminal HVAC asset."""
    return AirportForecastService(db).readiness(asset_id)


@router.post(
    "/predictions/airport/forecast/{asset_id}/train",
    response_model=AirportForecastTrainOut,
)
def train_airport_forecast(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> AirportForecastTrainOut:
    """Explicit per-TRM Prophet training (never invoked by GET forecast)."""
    return AirportForecastService(db).train(asset_id)


@router.get(
    "/predictions/airport/forecast/{asset_id}",
    response_model=AirportHvacLoadForecastOut,
)
def airport_hvac_load_forecast(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> AirportHvacLoadForecastOut:
    """
    HVAC load forecast for one terminal HVAC asset.

    Uses a valid Prophet artifact when available; otherwise Persistence baseline
    with ``fallback_used=True``. Does not train.
    """
    return AirportForecastService(db).forecast(asset_id)
