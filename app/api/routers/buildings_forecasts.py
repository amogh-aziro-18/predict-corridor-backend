"""Buildings HVAC load forecast API — per-plant Prophet / Persistence orchestration."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import db_dep
from app.api.schemas.buildings_forecast import (
    BuildingsForecastModelStatusListOut,
    BuildingsForecastModelStatusOut,
    BuildingsForecastReadinessOut,
    BuildingsForecastTrainOut,
    BuildingsHvacLoadForecastOut,
)
from app.services.buildings_forecast_service import BuildingsForecastService

router = APIRouter()


@router.get(
    "/predictions/buildings/forecast/status",
    response_model=BuildingsForecastModelStatusListOut,
)
def buildings_forecast_status_all(
    db: Session = Depends(db_dep),
) -> BuildingsForecastModelStatusListOut:
    """Model/artifact status for every Buildings HVAC plant."""
    return BuildingsForecastService(db).status_all()


@router.get(
    "/predictions/buildings/forecast/{asset_id}/status",
    response_model=BuildingsForecastModelStatusOut,
)
def buildings_forecast_status(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> BuildingsForecastModelStatusOut:
    """Model/artifact status for one HVAC plant."""
    return BuildingsForecastService(db).status(asset_id)


@router.get(
    "/predictions/buildings/forecast/{asset_id}/readiness",
    response_model=BuildingsForecastReadinessOut,
)
def buildings_forecast_readiness(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> BuildingsForecastReadinessOut:
    """U1.13.1 data readiness for one HVAC plant."""
    return BuildingsForecastService(db).readiness(asset_id)


@router.post(
    "/predictions/buildings/forecast/{asset_id}/train",
    response_model=BuildingsForecastTrainOut,
)
def train_buildings_forecast(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> BuildingsForecastTrainOut:
    """Explicit per-HVAC Prophet training (never invoked by GET forecast)."""
    return BuildingsForecastService(db).train(asset_id)


@router.get(
    "/predictions/buildings/forecast/{asset_id}",
    response_model=BuildingsHvacLoadForecastOut,
)
def buildings_hvac_load_forecast(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> BuildingsHvacLoadForecastOut:
    """
    HVAC load forecast for one plant.

    Uses a valid Prophet artifact when available; otherwise Persistence baseline
    with ``fallback_used=True``. Does not train.
    """
    return BuildingsForecastService(db).forecast(asset_id)
