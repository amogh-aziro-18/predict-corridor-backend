"""Buildings HVAC ML foundation — U1.13.1–U1.13.3.

GET forecast / GET predict never train.
"""

from app.ml.buildings.baselines import (
    BuildingsBaselineForecast,
    BuildingsForecastPoint,
    forecast_persistence,
    prepare_hvac_load_series,
)
from app.ml.buildings.constants import (
    ACCEPTED_QUALITY_VALUES,
    BUILDINGS_UTILITY_KIND,
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_FORECAST_INTERVAL,
    FEATURE_METRIC_KEYS,
    FORECAST_METRIC_KEYS,
    HVAC_PLANT_ASSET_ID_PREFIX,
    HVAC_PLANT_ASSET_TYPE,
    LABEL_STRATEGY,
    METRIC_UNITS,
    MIN_RESAMPLED_POINTS_FOR_POC,
    MIN_SPAN_FOR_POC_READY,
    MIN_TRAINING_POINTS_PROPHET,
    MODEL_ID_PERSISTENCE,
    MODEL_ID_PROPHET,
    MODEL_VERSION_BUILDINGS_PROPHET,
    MODEL_VERSION_BUILDINGS_XGBOOST,
    TARGET_METRIC_KEY,
    XGBOOST_BUILDINGS_HVAC_PDM_ARTIFACT_NAME,
)
from app.ml.buildings.dataset import BuildingsHvacDataReadiness, BuildingsHvacDatasetBuilder
from app.ml.buildings.loader import (
    load_hvac_plant_telemetry,
    resolve_hvac_plant_asset_ids,
)
from app.ml.buildings.features import BuildingsFeatureBuilder
from app.ml.buildings.labeling import add_buildings_labels, label_distribution
from app.ml.buildings.pdm_dataset import BuildingsPdmDatasetBuilder
from app.ml.buildings.prophet_model import (
    BuildingsProphetArtifact,
    BuildingsProphetArtifactError,
    BuildingsProphetError,
    BuildingsProphetInsufficientHistoryError,
    load_buildings_hvac_prophet_artifact,
    predict_buildings_hvac_prophet,
    train_buildings_hvac_prophet,
)
from app.ml.buildings.xgboost_model import (
    BuildingsXGBoostArtifact,
    load_artifact as load_buildings_hvac_xgboost_artifact,
    predict_buildings_xgboost,
    train_buildings_xgboost,
)

__all__ = [
    "ACCEPTED_QUALITY_VALUES",
    "BUILDINGS_UTILITY_KIND",
    "DEFAULT_FORECAST_HORIZON",
    "DEFAULT_FORECAST_INTERVAL",
    "FEATURE_METRIC_KEYS",
    "FORECAST_METRIC_KEYS",
    "HVAC_PLANT_ASSET_ID_PREFIX",
    "HVAC_PLANT_ASSET_TYPE",
    "LABEL_STRATEGY",
    "METRIC_UNITS",
    "MIN_RESAMPLED_POINTS_FOR_POC",
    "MIN_SPAN_FOR_POC_READY",
    "MIN_TRAINING_POINTS_PROPHET",
    "MODEL_ID_PERSISTENCE",
    "MODEL_ID_PROPHET",
    "MODEL_VERSION_BUILDINGS_PROPHET",
    "MODEL_VERSION_BUILDINGS_XGBOOST",
    "TARGET_METRIC_KEY",
    "XGBOOST_BUILDINGS_HVAC_PDM_ARTIFACT_NAME",
    "BuildingsBaselineForecast",
    "BuildingsFeatureBuilder",
    "BuildingsForecastPoint",
    "BuildingsHvacDataReadiness",
    "BuildingsHvacDatasetBuilder",
    "BuildingsPdmDatasetBuilder",
    "BuildingsProphetArtifact",
    "BuildingsProphetArtifactError",
    "BuildingsProphetError",
    "BuildingsProphetInsufficientHistoryError",
    "BuildingsXGBoostArtifact",
    "add_buildings_labels",
    "forecast_persistence",
    "label_distribution",
    "load_buildings_hvac_prophet_artifact",
    "load_buildings_hvac_xgboost_artifact",
    "load_hvac_plant_telemetry",
    "predict_buildings_hvac_prophet",
    "predict_buildings_xgboost",
    "prepare_hvac_load_series",
    "resolve_hvac_plant_asset_ids",
    "train_buildings_hvac_prophet",
    "train_buildings_xgboost",
]
