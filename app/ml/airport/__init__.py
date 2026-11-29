"""Airport terminal HVAC + fuel-farm ML — U3.13.1–U3.13.3.

Prophet forecast (TRM-*) with Persistence fallback; shared fuel-farm XGBoost PdM.
OI model-backed drafts arrive in U3.13.4. GET predict/forecast never train.
"""

from app.ml.airport.baselines import (
    AirportBaselineForecast,
    AirportForecastPoint,
    forecast_persistence,
    prepare_hvac_load_series,
)
from app.ml.airport.constants import (
    ACCEPTED_QUALITY_VALUES,
    AIRPORT_UTILITY_KIND,
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_FORECAST_INTERVAL,
    FEATURE_METRIC_KEYS,
    FORECAST_METRIC_KEYS,
    FUEL_FARM_ASSET_ID_PREFIX,
    FUEL_FARM_ASSET_TYPE,
    HVAC_LOAD_HIGH,
    HVAC_LOAD_LOW,
    LABEL_STRATEGY,
    METRIC_UNITS,
    MIN_RESAMPLED_POINTS_FOR_POC,
    MIN_SPAN_FOR_POC_READY,
    MIN_TRAINING_POINTS_PROPHET,
    MODEL_ID_PERSISTENCE,
    MODEL_ID_PROPHET,
    MODEL_VERSION_AIRPORT_PROPHET,
    MODEL_VERSION_AIRPORT_XGBOOST,
    PDM_METRIC_KEYS,
    PROPHET_AIRPORT_HVAC_LOAD_ARTIFACT_TEMPLATE,
    TARGET_METRIC_KEY,
    TERMINAL_HVAC_ASSET_ID_PREFIX,
    TERMINAL_HVAC_ASSET_TYPE,
    XGBOOST_AIRPORT_FUEL_FARM_PDM_ARTIFACT_NAME,
)
from app.ml.airport.dataset import AirportHvacDataReadiness, AirportHvacDatasetBuilder
from app.ml.airport.features import AirportFeatureBuilder
from app.ml.airport.labeling import add_airport_labels, label_distribution
from app.ml.airport.loader import (
    load_fuel_farm_telemetry,
    load_terminal_hvac_telemetry,
    resolve_fuel_farm_asset_ids,
    resolve_terminal_hvac_asset_ids,
)
from app.ml.airport.pdm_dataset import AirportPdmDatasetBuilder
from app.ml.airport.prophet_model import (
    AirportProphetArtifact,
    AirportProphetArtifactError,
    AirportProphetError,
    AirportProphetInsufficientHistoryError,
    load_airport_hvac_prophet_artifact,
    predict_airport_hvac_prophet,
    train_airport_hvac_prophet,
)
from app.ml.airport.xgboost_model import (
    AirportXGBoostArtifact,
    load_artifact,
    predict_airport_xgboost,
    train_airport_xgboost,
)

__all__ = [
    "ACCEPTED_QUALITY_VALUES",
    "AIRPORT_UTILITY_KIND",
    "DEFAULT_FORECAST_HORIZON",
    "DEFAULT_FORECAST_INTERVAL",
    "FEATURE_METRIC_KEYS",
    "FORECAST_METRIC_KEYS",
    "FUEL_FARM_ASSET_ID_PREFIX",
    "FUEL_FARM_ASSET_TYPE",
    "HVAC_LOAD_HIGH",
    "HVAC_LOAD_LOW",
    "LABEL_STRATEGY",
    "METRIC_UNITS",
    "MIN_RESAMPLED_POINTS_FOR_POC",
    "MIN_SPAN_FOR_POC_READY",
    "MIN_TRAINING_POINTS_PROPHET",
    "MODEL_ID_PERSISTENCE",
    "MODEL_ID_PROPHET",
    "MODEL_VERSION_AIRPORT_PROPHET",
    "MODEL_VERSION_AIRPORT_XGBOOST",
    "PDM_METRIC_KEYS",
    "PROPHET_AIRPORT_HVAC_LOAD_ARTIFACT_TEMPLATE",
    "TARGET_METRIC_KEY",
    "TERMINAL_HVAC_ASSET_ID_PREFIX",
    "TERMINAL_HVAC_ASSET_TYPE",
    "XGBOOST_AIRPORT_FUEL_FARM_PDM_ARTIFACT_NAME",
    "AirportBaselineForecast",
    "AirportFeatureBuilder",
    "AirportForecastPoint",
    "AirportHvacDataReadiness",
    "AirportHvacDatasetBuilder",
    "AirportPdmDatasetBuilder",
    "AirportProphetArtifact",
    "AirportProphetArtifactError",
    "AirportProphetError",
    "AirportProphetInsufficientHistoryError",
    "AirportXGBoostArtifact",
    "add_airport_labels",
    "forecast_persistence",
    "label_distribution",
    "load_airport_hvac_prophet_artifact",
    "load_artifact",
    "load_fuel_farm_telemetry",
    "load_terminal_hvac_telemetry",
    "predict_airport_hvac_prophet",
    "predict_airport_xgboost",
    "prepare_hvac_load_series",
    "resolve_fuel_farm_asset_ids",
    "resolve_terminal_hvac_asset_ids",
    "train_airport_hvac_prophet",
    "train_airport_xgboost",
]
