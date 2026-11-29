"""Rail signalling-cabin predictive-maintenance API — U4.13.3."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import db_dep
from app.api.schemas.rail_maintenance_prediction import (
    RailMaintenanceModelStatusOut,
    RailMaintenancePredictionOut,
    RailMaintenanceTrainOut,
)
from app.services.rail_predictive_maintenance_service import (
    RailPredictiveMaintenanceService,
)

router = APIRouter()


@router.post(
    "/predictions/rail/maintenance/train",
    response_model=RailMaintenanceTrainOut,
)
def train_rail_maintenance_model(
    db: Session = Depends(db_dep),
) -> RailMaintenanceTrainOut:
    result = RailPredictiveMaintenanceService(db).train()
    return RailMaintenanceTrainOut.model_validate(result)


@router.get(
    "/predictions/rail/maintenance/status",
    response_model=RailMaintenanceModelStatusOut,
)
def rail_maintenance_model_status(
    db: Session = Depends(db_dep),
) -> RailMaintenanceModelStatusOut:
    result = RailPredictiveMaintenanceService(db).status()
    return RailMaintenanceModelStatusOut.model_validate(result)


@router.get(
    "/predictions/rail/maintenance",
    response_model=list[RailMaintenancePredictionOut],
)
def list_rail_maintenance_predictions(
    db: Session = Depends(db_dep),
) -> list[RailMaintenancePredictionOut]:
    predictions = RailPredictiveMaintenanceService(db).predict_all()
    return [RailMaintenancePredictionOut.model_validate(item) for item in predictions]


@router.get(
    "/predictions/rail/maintenance/{asset_id}",
    response_model=RailMaintenancePredictionOut,
)
def get_rail_maintenance_prediction(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> RailMaintenancePredictionOut:
    result = RailPredictiveMaintenanceService(db).predict_asset(asset_id)
    return RailMaintenancePredictionOut.model_validate(result)
