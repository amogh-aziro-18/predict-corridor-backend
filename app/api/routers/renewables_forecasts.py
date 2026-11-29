"""Renewables generation forecast API — per-asset Prophet / Persistence orchestration."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import db_dep
from app.api.schemas.renewables_forecast import (
    RenewablesActivePowerForecastOut,
    RenewablesForecastModelStatusListOut,
    RenewablesForecastModelStatusOut,
    RenewablesForecastReadinessOut,
    RenewablesForecastTrainOut,
)
from app.services.renewables_forecast_service import RenewablesForecastService

router = APIRouter()


@router.get(
    "/predictions/renewables/forecast/status",
    response_model=RenewablesForecastModelStatusListOut,
)
def renewables_forecast_status_all(
    db: Session = Depends(db_dep),
) -> RenewablesForecastModelStatusListOut:
    """Model/artifact status for every Renewables solar_array / wind_turbine."""
    return RenewablesForecastService(db).status_all()


@router.get(
    "/predictions/renewables/forecast/{asset_id}/status",
    response_model=RenewablesForecastModelStatusOut,
)
def renewables_forecast_status(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> RenewablesForecastModelStatusOut:
    """Model/artifact status for one generation asset."""
    return RenewablesForecastService(db).status(asset_id)


@router.get(
    "/predictions/renewables/forecast/{asset_id}/readiness",
    response_model=RenewablesForecastReadinessOut,
)
def renewables_forecast_readiness(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> RenewablesForecastReadinessOut:
    """U2.13.1 data readiness for one solar_array / wind_turbine."""
    return RenewablesForecastService(db).readiness(asset_id)


@router.post(
    "/predictions/renewables/forecast/{asset_id}/train",
    response_model=RenewablesForecastTrainOut,
)
def train_renewables_forecast(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> RenewablesForecastTrainOut:
    """Explicit per-generation Prophet training (never invoked by GET forecast)."""
    return RenewablesForecastService(db).train(asset_id)


@router.get(
    "/predictions/renewables/forecast/{asset_id}",
    response_model=RenewablesActivePowerForecastOut,
)
def renewables_active_power_forecast(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> RenewablesActivePowerForecastOut:
    """
    Active power forecast for one SOL/WT asset.

    Uses a valid Prophet artifact when available; otherwise Persistence baseline
    with ``fallback_used=True``. Does not train.
    """
    return RenewablesForecastService(db).forecast(asset_id)
