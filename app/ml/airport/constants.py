"""Constants for Airport terminal HVAC ML dataset foundation — Phase U3.13.1.

POC ASSUMPTION — NOT AIRSIDE / ICAO / FUEL-RUL STANDARD.
Resample intervals and the two-hour readiness threshold follow Buildings / Road
forecast conventions (DOMAIN_CONTRACT §12) — not verified airside rules.
"""

from __future__ import annotations

from datetime import timedelta

AIRPORT_UTILITY_KIND = "airport"
TERMINAL_HVAC_ASSET_TYPE = "terminal_hvac"
# Model-level terminal HVAC ID contract (no DB). Catalog/type checks remain in loader.
TERMINAL_HVAC_ASSET_ID_PREFIX = "TRM-"

# Target for future terminal HVAC load forecasting (U3.13.2+).
TARGET_METRIC_KEY = "hvac_load_pct"

# Candidate explanatory features — not mandatory predictors in U3.13.1.
# Peer Buildings HVAC feature set (DOMAIN_CONTRACT §12).
FEATURE_METRIC_KEYS: tuple[str, ...] = (
    "space_temp_c",
    "power_draw_kw",
)

# Metrics loaded into the per-TRM panel (target + feature candidates).
# lighting_ok / fuel_system_ok / pump_online / AQI intentionally excluded
# (DOMAIN_CONTRACT §12 OOS for forecast panel).
FORECAST_METRIC_KEYS: tuple[str, ...] = (TARGET_METRIC_KEY, *FEATURE_METRIC_KEYS)

METRIC_UNITS: dict[str, str] = {
    "hvac_load_pct": "%",
    "space_temp_c": "°C",
    "power_draw_kw": "kW",
}

# Telemetry quality: only explicitly good readings participate in the dataset.
# Unknown / poor / estimated flags are dropped — never silently promoted to good.
ACCEPTED_QUALITY_VALUES: frozenset[str] = frozenset({"good"})

# Dense Airport simulator ticks (~5s default) → prefer 1-minute bins when span
# allows (Buildings/Road/Gas/Power forecast parity); otherwise keep second-level cadence.
PREFERRED_RESAMPLE_FREQ = "1min"
FALLBACK_RESAMPLE_FREQ = "1s"

# When observed wall-clock span reaches this, prefer minute bins.
MIN_SPAN_FOR_MINUTE_RESAMPLE = timedelta(hours=2)

# U3.13.1 POC readiness threshold — Buildings/Road peer; configurable, not a quality guarantee.
MIN_SPAN_FOR_POC_READY = timedelta(hours=2)

# Soft floor so empty/near-empty panels are reported as insufficient even if
# timestamps happen to span two hours with almost no points.
MIN_RESAMPLED_POINTS_FOR_POC = 10

# Per-TRM newest-window budget (Power / Road / Buildings loader pattern).
HISTORY_ROWS_PER_ASSET = 50_000

DEFAULT_HISTORY_LIMIT = 100_000

# ---------------------------------------------------------------------------
# U3.13.2 forecast defaults (constants only — train/APIs in U3.13.2)
# ---------------------------------------------------------------------------
# Buildings/Road-like short horizon: dense sim ticks (~5s) benefit from 1h @ 1min.
# POC ASSUMPTION — not an airside forecast-accuracy standard.
DEFAULT_FORECAST_HORIZON = timedelta(hours=1)
DEFAULT_FORECAST_INTERVAL = "1min"

MODEL_ID_PROPHET = "prophet"
MODEL_ID_PERSISTENCE = "persistence"
MODEL_ID_XGBOOST = "xgboost"
MODEL_VERSION_AIRPORT_PROPHET = "airport_hvac_load_prophet_v1"
SUPPORTED_AIRPORT_PROPHET_MODEL_VERSIONS: frozenset[str] = frozenset(
    {MODEL_VERSION_AIRPORT_PROPHET}
)
MODEL_VERSION_AIRPORT_XGBOOST = "airport_fuel_farm_pdm_xgboost_v1"
SUPPORTED_AIRPORT_XGBOOST_MODEL_VERSIONS: frozenset[str] = frozenset(
    {MODEL_VERSION_AIRPORT_XGBOOST}
)

# Minimum Prophet training rows (Buildings/Road/Power/Gas parity) after readiness gate.
MIN_TRAINING_POINTS_PROPHET = 10

# Chronological evaluation (Road Prophet holdout parity).
HOLDOUT_FRACTION = 0.20
MIN_HOLDOUT_POINTS = 5

# HVAC load POC clamp band (percent).
HVAC_LOAD_LOW = 0.0
HVAC_LOAD_HIGH = 100.0

# ---------------------------------------------------------------------------
# U3.13.3 XGBoost PdM stubs — fuel_farm only (FUEL-*) — names/constants only
# ---------------------------------------------------------------------------
FUEL_FARM_ASSET_TYPE = "fuel_farm"
FUEL_FARM_ASSET_ID_PREFIX = "FUEL-"
# PdM evidence keys (not forecast targets — DOMAIN_CONTRACT §12).
PDM_METRIC_KEYS: tuple[str, ...] = (
    "power_draw_kw",
    "fuel_level_pct",
    "fuel_system_ok",
)
PDM_METRIC_UNITS: dict[str, str] = {
    "power_draw_kw": "kW",
    "fuel_level_pct": "%",
    "fuel_system_ok": "flag",
}
DEFAULT_PDM_RESAMPLE_FREQ = "10s"
DEFAULT_PDM_ROLLING_WINDOW = 12
DEFAULT_PDM_RESAMPLE_ENABLED = False
MIN_PDM_TRAINING_ROWS = 40
MIN_PDM_POSITIVE_ROWS = 6
MIN_PDM_NEGATIVE_ROWS = 6
# POC ASSUMPTION — operational-risk score threshold (Buildings/Renewables score≥5 parity).
PDM_LABEL_SCORE_THRESHOLD = 5
LABEL_STRATEGY = "airport_fuel_farm_operational_risk_v1"
PDM_HISTORY_ROWS_PER_ASSET = 12_000
# Demo corridor fuel-farm nominals (seed_catalog mid-range) — feature defaults only.
# POC ASSUMPTION — not fuel-QA / airside metering.
DEFAULT_NOMINAL_FUEL_LEVEL_PCT = 66.0
DEFAULT_NOMINAL_POWER_DRAW_KW = 19.0

# ---------------------------------------------------------------------------
# Artifact filename templates (named now; not written in U3.13.1)
# ---------------------------------------------------------------------------
# One Prophet artifact per terminal_hvac (never pooled).
PROPHET_AIRPORT_HVAC_LOAD_ARTIFACT_TEMPLATE = "prophet_airport_hvac_load_{asset_id}.pkl"
# One shared XGBoost PdM artifact for all fuel farms (U3.13.3).
XGBOOST_AIRPORT_FUEL_FARM_PDM_ARTIFACT_NAME = "xgboost_airport_fuel_farm_pdm.pkl"
