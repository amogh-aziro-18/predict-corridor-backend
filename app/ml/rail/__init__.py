"""Rail ML — U4.13.1 dataset + U4.13.2 Prophet forecast + U4.13.3 XGBoost PdM.

Chronological prep + readiness (U4.13.1); per-TRAC Prophet / Persistence
traction_load_pct forecast (U4.13.2); shared SIG-* signalling XGBoost PdM
(U4.13.3). OI / FE Train arrive in U4.13.4–13.5. GET never trains.
"""

from app.ml.rail.baselines import (
    RailBaselineForecast,
    RailForecastPoint,
    forecast_persistence,
    prepare_traction_load_series,
)
from app.ml.rail.constants import (
    ACCEPTED_QUALITY_VALUES,
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_FORECAST_INTERVAL,
    FEATURE_METRIC_KEYS,
    FORECAST_METRIC_KEYS,
    LABEL_STRATEGY,
    METRIC_UNITS,
    MIN_RESAMPLED_POINTS_FOR_POC,
    MIN_SPAN_FOR_POC_READY,
    MIN_TRAINING_POINTS_PROPHET,
    MODEL_ID_PERSISTENCE,
    MODEL_ID_PROPHET,
    MODEL_VERSION_RAIL_PROPHET,
    MODEL_VERSION_RAIL_XGBOOST,
    PDM_METRIC_KEYS,
    PROPHET_RAIL_TRACTION_LOAD_ARTIFACT_TEMPLATE,
    RAIL_UTILITY_KIND,
    SIGNALLING_CABIN_ASSET_ID_PREFIX,
    SIGNALLING_CABIN_ASSET_TYPE,
    TARGET_METRIC_KEY,
    TRACTION_LOAD_HIGH,
    TRACTION_LOAD_LOW,
    TRACTION_SUBSTATION_ASSET_ID_PREFIX,
    TRACTION_SUBSTATION_ASSET_TYPE,
    XGBOOST_RAIL_SIGNALLING_PDM_ARTIFACT_NAME,
)
from app.ml.rail.dataset import RailTractionDataReadiness, RailTractionDatasetBuilder
from app.ml.rail.features import RailFeatureBuilder
from app.ml.rail.labeling import add_rail_labels, label_distribution
from app.ml.rail.loader import (
    load_signalling_cabin_telemetry,
    load_traction_telemetry,
    resolve_signalling_cabin_asset_ids,
    resolve_traction_substation_asset_ids,
)
from app.ml.rail.pdm_dataset import RailPdmDatasetBuilder
from app.ml.rail.prophet_model import (
    RailProphetArtifact,
    RailProphetArtifactError,
    RailProphetError,
    RailProphetInsufficientHistoryError,
    load_rail_traction_prophet_artifact,
    predict_rail_traction_prophet,
    save_rail_traction_prophet_artifact,
    traction_load_series_to_prophet_frame,
    train_rail_traction_prophet,
)
from app.ml.rail.xgboost_model import (
    RailXGBoostArtifact,
    load_artifact,
    predict_rail_xgboost,
    train_rail_xgboost,
)

__all__ = [
    "ACCEPTED_QUALITY_VALUES",
    "DEFAULT_FORECAST_HORIZON",
    "DEFAULT_FORECAST_INTERVAL",
    "FEATURE_METRIC_KEYS",
    "FORECAST_METRIC_KEYS",
    "LABEL_STRATEGY",
    "METRIC_UNITS",
    "MIN_RESAMPLED_POINTS_FOR_POC",
    "MIN_SPAN_FOR_POC_READY",
    "MIN_TRAINING_POINTS_PROPHET",
    "MODEL_ID_PERSISTENCE",
    "MODEL_ID_PROPHET",
    "MODEL_VERSION_RAIL_PROPHET",
    "MODEL_VERSION_RAIL_XGBOOST",
    "PDM_METRIC_KEYS",
    "PROPHET_RAIL_TRACTION_LOAD_ARTIFACT_TEMPLATE",
    "RAIL_UTILITY_KIND",
    "SIGNALLING_CABIN_ASSET_ID_PREFIX",
    "SIGNALLING_CABIN_ASSET_TYPE",
    "TARGET_METRIC_KEY",
    "TRACTION_LOAD_HIGH",
    "TRACTION_LOAD_LOW",
    "TRACTION_SUBSTATION_ASSET_ID_PREFIX",
    "TRACTION_SUBSTATION_ASSET_TYPE",
    "XGBOOST_RAIL_SIGNALLING_PDM_ARTIFACT_NAME",
    "RailBaselineForecast",
    "RailFeatureBuilder",
    "RailForecastPoint",
    "RailPdmDatasetBuilder",
    "RailProphetArtifact",
    "RailProphetArtifactError",
    "RailProphetError",
    "RailProphetInsufficientHistoryError",
    "RailTractionDataReadiness",
    "RailTractionDatasetBuilder",
    "RailXGBoostArtifact",
    "add_rail_labels",
    "forecast_persistence",
    "label_distribution",
    "load_artifact",
    "load_rail_traction_prophet_artifact",
    "load_signalling_cabin_telemetry",
    "load_traction_telemetry",
    "predict_rail_traction_prophet",
    "predict_rail_xgboost",
    "prepare_traction_load_series",
    "resolve_signalling_cabin_asset_ids",
    "resolve_traction_substation_asset_ids",
    "save_rail_traction_prophet_artifact",
    "traction_load_series_to_prophet_frame",
    "train_rail_traction_prophet",
    "train_rail_xgboost",
]
