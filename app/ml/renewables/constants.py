"""Constants for Renewables generation ML dataset foundation — Phase U2.13.1.

POC ASSUMPTION — NOT PLANT-METERING / FORECAST-ACCURACY STANDARD.
Resample intervals and the two-hour readiness threshold follow Buildings / Road
forecast conventions (DOMAIN_CONTRACT §12) — not verified plant rules.
"""

from __future__ import annotations

from datetime import timedelta

RENEWABLES_UTILITY_KIND = "renewables"

# Forecast entity types (INV / inverter_station are OOS for forecast resolve).
SOLAR_ARRAY_ASSET_TYPE = "solar_array"
WIND_TURBINE_ASSET_TYPE = "wind_turbine"
GENERATION_ASSET_TYPES: frozenset[str] = frozenset(
    {SOLAR_ARRAY_ASSET_TYPE, WIND_TURBINE_ASSET_TYPE}
)
SOLAR_ARRAY_ASSET_ID_PREFIX = "SOL-"
WIND_TURBINE_ASSET_ID_PREFIX = "WT-"
GENERATION_ASSET_ID_PREFIXES: tuple[str, ...] = (
    SOLAR_ARRAY_ASSET_ID_PREFIX,
    WIND_TURBINE_ASSET_ID_PREFIX,
)

# Target for future generation forecasting (U2.13.2+).
TARGET_METRIC_KEY = "active_power_kw"

# POC ASSUMPTION — NOT PLANT-METERING STANDARD.
# Clamp domain for active_power_kw predictions / series prep. Demo corridor
# solar ~250 kW, wind ~500 kW; 1000 kW ceiling leaves headroom without
# claiming certified plant nameplate limits.
ACTIVE_POWER_KW_LOW = 0.0
ACTIVE_POWER_KW_HIGH = 1000.0

# Candidate explanatory features — not mandatory predictors in U2.13.1.
# energy_today_kwh is context only (not a label / not billing-grade).
# inverter_online is OOS as a forecast target (DOMAIN_CONTRACT §12).
SOLAR_FEATURE_METRIC_KEYS: tuple[str, ...] = (
    "solar_irradiance_wm2",
    "energy_today_kwh",
)
WIND_FEATURE_METRIC_KEYS: tuple[str, ...] = (
    "wind_speed_ms",
    "energy_today_kwh",
)
FEATURE_METRIC_KEYS: tuple[str, ...] = (
    "solar_irradiance_wm2",
    "wind_speed_ms",
    "energy_today_kwh",
)

# Metrics loaded into the per-generation panel (target + feature candidates).
# AQI and inverter_online are intentionally excluded (DOMAIN_CONTRACT §12 OOS).
FORECAST_METRIC_KEYS: tuple[str, ...] = (TARGET_METRIC_KEY, *FEATURE_METRIC_KEYS)

METRIC_UNITS: dict[str, str] = {
    "active_power_kw": "kW",
    "solar_irradiance_wm2": "W/m²",
    "wind_speed_ms": "m/s",
    "energy_today_kwh": "kWh",
}

# Telemetry quality: only explicitly good readings participate in the dataset.
# Unknown / poor / estimated flags are dropped — never silently promoted to good.
ACCEPTED_QUALITY_VALUES: frozenset[str] = frozenset({"good"})

# Dense Renewables simulator ticks (~5s default) → prefer 1-minute bins when span
# allows (Buildings/Road/Gas/Power forecast parity); otherwise keep second-level cadence.
PREFERRED_RESAMPLE_FREQ = "1min"
FALLBACK_RESAMPLE_FREQ = "1s"

# When observed wall-clock span reaches this, prefer minute bins.
MIN_SPAN_FOR_MINUTE_RESAMPLE = timedelta(hours=2)

# U2.13.1 POC readiness threshold — Buildings/Road peer; configurable, not a quality guarantee.
MIN_SPAN_FOR_POC_READY = timedelta(hours=2)

# Soft floor so empty/near-empty panels are reported as insufficient even if
# timestamps happen to span two hours with almost no points.
MIN_RESAMPLED_POINTS_FOR_POC = 10

# Per-asset newest-window budget (Power / Road / Buildings loader pattern).
HISTORY_ROWS_PER_ASSET = 50_000

DEFAULT_HISTORY_LIMIT = 100_000

# ---------------------------------------------------------------------------
# U2.13.2 forecast defaults (constants only — train/APIs in U2.13.2)
# ---------------------------------------------------------------------------
# Road/Buildings-like short horizon: dense sim ticks (~5s) benefit from 1h @ 1min.
# POC ASSUMPTION — not a plant metering standard.
DEFAULT_FORECAST_HORIZON = timedelta(hours=1)
DEFAULT_FORECAST_INTERVAL = "1min"

MODEL_ID_PROPHET = "prophet"
MODEL_ID_PERSISTENCE = "persistence"
MODEL_ID_XGBOOST = "xgboost"
MODEL_VERSION_RENEWABLES_PROPHET = "renewables_active_power_prophet_v1"
SUPPORTED_RENEWABLES_PROPHET_MODEL_VERSIONS: frozenset[str] = frozenset(
    {MODEL_VERSION_RENEWABLES_PROPHET}
)
MODEL_VERSION_RENEWABLES_XGBOOST = "renewables_inverter_pdm_xgboost_v1"
SUPPORTED_RENEWABLES_XGBOOST_MODEL_VERSIONS: frozenset[str] = frozenset(
    {MODEL_VERSION_RENEWABLES_XGBOOST}
)

# Minimum Prophet training rows (Buildings/Road/Power/Gas parity) after readiness gate.
MIN_TRAINING_POINTS_PROPHET = 10

# Chronological evaluation (Road Prophet holdout parity).
HOLDOUT_FRACTION = 0.20
MIN_HOLDOUT_POINTS = 5

# ---------------------------------------------------------------------------
# U2.13.3 XGBoost PdM — inverter_station only (INV-*)
# ---------------------------------------------------------------------------
INVERTER_STATION_ASSET_TYPE = "inverter_station"
INVERTER_STATION_ASSET_ID_PREFIX = "INV-"
# inverter_online is PdM evidence (not a forecast target — DOMAIN_CONTRACT §12).
PDM_METRIC_KEYS: tuple[str, ...] = (
    "active_power_kw",
    "inverter_efficiency_pct",
    "inverter_online",
)
PDM_METRIC_UNITS: dict[str, str] = {
    "active_power_kw": "kW",
    "inverter_efficiency_pct": "%",
    "inverter_online": "flag",
}
DEFAULT_PDM_RESAMPLE_FREQ = "10s"
DEFAULT_PDM_ROLLING_WINDOW = 12
DEFAULT_PDM_RESAMPLE_ENABLED = False
MIN_PDM_TRAINING_ROWS = 40
MIN_PDM_POSITIVE_ROWS = 6
MIN_PDM_NEGATIVE_ROWS = 6
# POC ASSUMPTION — operational-risk score threshold (Buildings score≥5 parity).
PDM_LABEL_SCORE_THRESHOLD = 5
LABEL_STRATEGY = "renewables_inverter_operational_risk_v1"
PDM_HISTORY_ROWS_PER_ASSET = 12_000
# Demo corridor inverter nominals (seed_catalog) — used as feature defaults only.
DEFAULT_NOMINAL_ACTIVE_POWER_KW = 750.0
DEFAULT_NOMINAL_INVERTER_EFFICIENCY_PCT = 96.0

# ---------------------------------------------------------------------------
# Artifact filename templates (named now; not written in U2.13.1)
# ---------------------------------------------------------------------------
# One Prophet artifact per solar_array / wind_turbine (never pooled).
PROPHET_RENEWABLES_ACTIVE_POWER_ARTIFACT_TEMPLATE = (
    "prophet_renewables_active_power_{asset_id}.pkl"
)
# One shared XGBoost PdM artifact for all inverter stations (U2.13.3).
XGBOOST_RENEWABLES_INVERTER_PDM_ARTIFACT_NAME = "xgboost_renewables_inverter_pdm.pkl"
