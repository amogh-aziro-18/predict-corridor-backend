"""Renewables inverter predictive-maintenance API — U2.13.3."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import db_dep
from app.api.schemas.renewables_maintenance_prediction import (
    RenewablesMaintenanceModelStatusOut,
    RenewablesMaintenancePredictionOut,
    RenewablesMaintenanceTrainOut,
)
from app.services.renewables_predictive_maintenance_service import (
    RenewablesPredictiveMaintenanceService,
)

router = APIRouter()


@router.post(
    "/predictions/renewables/maintenance/train",
    response_model=RenewablesMaintenanceTrainOut,
)
def train_renewables_maintenance_model(
    db: Session = Depends(db_dep),
) -> RenewablesMaintenanceTrainOut:
    result = RenewablesPredictiveMaintenanceService(db).train()
    return RenewablesMaintenanceTrainOut.model_validate(result)


@router.get(
    "/predictions/renewables/maintenance/status",
    response_model=RenewablesMaintenanceModelStatusOut,
)
def renewables_maintenance_model_status(
    db: Session = Depends(db_dep),
) -> RenewablesMaintenanceModelStatusOut:
    result = RenewablesPredictiveMaintenanceService(db).status()
    return RenewablesMaintenanceModelStatusOut.model_validate(result)


@router.get(
    "/predictions/renewables/maintenance",
    response_model=list[RenewablesMaintenancePredictionOut],
)
def list_renewables_maintenance_predictions(
    db: Session = Depends(db_dep),
) -> list[RenewablesMaintenancePredictionOut]:
    predictions = RenewablesPredictiveMaintenanceService(db).predict_all()
    return [
        RenewablesMaintenancePredictionOut.model_validate(item) for item in predictions
    ]


@router.get(
    "/predictions/renewables/maintenance/{asset_id}",
    response_model=RenewablesMaintenancePredictionOut,
)
def get_renewables_maintenance_prediction(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> RenewablesMaintenancePredictionOut:
    result = RenewablesPredictiveMaintenanceService(db).predict_asset(asset_id)
    return RenewablesMaintenancePredictionOut.model_validate(result)
