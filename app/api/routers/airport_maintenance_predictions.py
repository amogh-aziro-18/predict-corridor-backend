"""Airport fuel-farm predictive-maintenance API — U3.13.3."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import db_dep
from app.api.schemas.airport_maintenance_prediction import (
    AirportMaintenanceModelStatusOut,
    AirportMaintenancePredictionOut,
    AirportMaintenanceTrainOut,
)
from app.services.airport_predictive_maintenance_service import (
    AirportPredictiveMaintenanceService,
)

router = APIRouter()


@router.post(
    "/predictions/airport/maintenance/train",
    response_model=AirportMaintenanceTrainOut,
)
def train_airport_maintenance_model(
    db: Session = Depends(db_dep),
) -> AirportMaintenanceTrainOut:
    result = AirportPredictiveMaintenanceService(db).train()
    return AirportMaintenanceTrainOut.model_validate(result)


@router.get(
    "/predictions/airport/maintenance/status",
    response_model=AirportMaintenanceModelStatusOut,
)
def airport_maintenance_model_status(
    db: Session = Depends(db_dep),
) -> AirportMaintenanceModelStatusOut:
    result = AirportPredictiveMaintenanceService(db).status()
    return AirportMaintenanceModelStatusOut.model_validate(result)


@router.get(
    "/predictions/airport/maintenance",
    response_model=list[AirportMaintenancePredictionOut],
)
def list_airport_maintenance_predictions(
    db: Session = Depends(db_dep),
) -> list[AirportMaintenancePredictionOut]:
    predictions = AirportPredictiveMaintenanceService(db).predict_all()
    return [
        AirportMaintenancePredictionOut.model_validate(item) for item in predictions
    ]


@router.get(
    "/predictions/airport/maintenance/{asset_id}",
    response_model=AirportMaintenancePredictionOut,
)
def get_airport_maintenance_prediction(
    asset_id: str,
    db: Session = Depends(db_dep),
) -> AirportMaintenancePredictionOut:
    result = AirportPredictiveMaintenanceService(db).predict_asset(asset_id)
    return AirportMaintenancePredictionOut.model_validate(result)
