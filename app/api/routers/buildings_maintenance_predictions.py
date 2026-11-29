"""Buildings HVAC predictive-maintenance API — U1.13.3."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import db_dep
from app.api.schemas.buildings_maintenance_prediction import (
    BuildingsMaintenanceModelStatusOut,
    BuildingsMaintenancePredictionOut,
    BuildingsMaintenanceTrainOut,
)
from app.services.buildings_predictive_maintenance_service import (
    BuildingsPredictiveMaintenanceService,
)

router = APIRouter()


@router.post(
    "/predictions/buildings/maintenance/train",
    response_model=BuildingsMaintenanceTrainOut,
)
def train_buildings_maintenance_model(
    db: Session = Depends(db_dep),
) -> BuildingsMaintenanceTrainOut:
    result = BuildingsPredictiveMaintenanceService(db).train()
    return BuildingsMaintenanceTrainOut.model_validate(result)


@router.get(
    "/predictions/buildings/maintenance/status",
    response_model=BuildingsMaintenanceModelStatusOut,
)
def buildings_maintenance_model_status(
    db: Session = Depends(db_dep),
) -> BuildingsMaintenanceModelStatusOut:
    result = BuildingsPredictiveMaintenanceService(db).status()
    return BuildingsMaintenanceModelStatusOut.model_validate(result)


@router.get(
    "/predictions/buildings/maintenance",
    response_model=list[BuildingsMaintenancePredictionOut],
)
def list_buildings_maintenance_predictions(
    db: Session = Depends(db_dep),
) -> list[BuildingsMaintenancePredictionOut]:
    predictions = BuildingsPredictiveMaintenanceService(db).predict_all()
    return [BuildingsMaintenancePredictionOut.model_validate(item) for item in predictions]


@router.get(
    "/predictions/buildings/maintenance/{asset_id}",
    response_model=BuildingsMaintenancePredictionOut,
)
def get_buildings_maintenance_prediction(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> BuildingsMaintenancePredictionOut:
    result = BuildingsPredictiveMaintenanceService(db).predict_asset(asset_id)
    return BuildingsMaintenancePredictionOut.model_validate(result)
