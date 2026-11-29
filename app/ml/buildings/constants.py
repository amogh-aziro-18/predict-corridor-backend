"""Constants for Buildings HVAC ML dataset foundation — Phase U1.13.1.

POC ASSUMPTION — NOT FACILITIES-ENGINEERING / FORECAST-ACCURACY STANDARD.
Resample intervals and the two-hour readiness threshold follow Road / Gas
forecast conventions (DOMAIN_CONTRACT §12) — not verified BMS rules.
"""

from __future__ import annotations

from datetime import timedelta

BUILDINGS_UTILITY_KIND = "buildings"
HVAC_PLANT_ASSET_TYPE = "hvac_plant"
# Model-level HVAC plant ID contract (no DB). Catalog/type checks remain in loader.
HVAC_PLANT_ASSET_ID_PREFIX = "HVAC-"

# Target for future HVAC load forecasting (U1.13.2+).
TARGET_METRIC_KEY = "hvac_load_pct"

# Candidate explanatory features — not mandatory predictors in U1.13.1.
# Used later for PdM (U1.13.3) and forecast context.
FEATURE_METRIC_KEYS: tuple[str, ...] = (
    "space_temp_c",
    "power_draw_kw",
)

# Metrics loaded into the per-HVAC panel (target + feature candidates).
# fire_panel_ok / service_up are intentionally excluded (DOMAIN_CONTRACT §12 OOS).
FORECAST_METRIC_KEYS: tuple[str, ...] = (TARGET_METRIC_KEY, *FEATURE_METRIC_KEYS)

METRIC_UNITS: dict[str, str] = {
    "hvac_load_pct": "%",
    "space_temp_c": "°C",
    "power_draw_kw": "kW",
}

# Telemetry quality: only explicitly good readings participate in the dataset.
# Unknown / poor / estimated flags are dropped — never silently promoted to good.
ACCEPTED_QUALITY_VALUES: frozenset[str] = frozenset({"good"})

# Dense Buildings simulator ticks (~5s default) → prefer 1-minute bins when span
# allows (Road/Gas/Power forecast parity); otherwise keep second-level cadence.
PREFERRED_RESAMPLE_FREQ = "1min"
FALLBACK_RESAMPLE_FREQ = "1s"

# When observed wall-clock span reaches this, prefer minute bins.
MIN_SPAN_FOR_MINUTE_RESAMPLE = timedelta(hours=2)

# U1.13.1 POC readiness threshold — Road-like; configurable, not a quality guarantee.
MIN_SPAN_FOR_POC_READY = timedelta(hours=2)

# Soft floor so empty/near-empty panels are reported as insufficient even if
# timestamps happen to span two hours with almost no points.
MIN_RESAMPLED_POINTS_FOR_POC = 10

# Per-HVAC newest-window budget (Power / Road loader pattern).
HISTORY_ROWS_PER_ASSET = 50_000

DEFAULT_HISTORY_LIMIT = 100_000

# ---------------------------------------------------------------------------
# U1.13.2 forecast defaults
# ---------------------------------------------------------------------------
# Road-like short horizon: dense sim ticks (~5s) benefit from 1h @ 1min rather
# than Gas/Power 24h demand horizons. POC ASSUMPTION — not a BMS standard.
DEFAULT_FORECAST_HORIZON = timedelta(hours=1)
DEFAULT_FORECAST_INTERVAL = "1min"

MODEL_ID_PROPHET = "prophet"
MODEL_ID_PERSISTENCE = "persistence"
MODEL_ID_XGBOOST = "xgboost"
MODEL_VERSION_BUILDINGS_PROPHET = "buildings_hvac_load_prophet_v1"
SUPPORTED_BUILDINGS_PROPHET_MODEL_VERSIONS: frozenset[str] = frozenset(
    {MODEL_VERSION_BUILDINGS_PROPHET}
)
MODEL_VERSION_BUILDINGS_XGBOOST = "buildings_hvac_pdm_xgboost_v1"

# Minimum Prophet training rows (Road/Power/Gas parity) after readiness gate.
MIN_TRAINING_POINTS_PROPHET = 10

# Chronological evaluation (Road Prophet holdout parity).
HOLDOUT_FRACTION = 0.20
MIN_HOLDOUT_POINTS = 5

# HVAC load POC clamp band (percent).
HVAC_LOAD_LOW = 0.0
HVAC_LOAD_HIGH = 100.0

# ---------------------------------------------------------------------------
# U1.13.3 XGBoost PdM (single shared corridor model — Gas/Power parity)
# ---------------------------------------------------------------------------
# Tuned for 4 HVAC plants (Gas-scale mins, slightly lower positives for POC).
# POC ASSUMPTION — not a facilities-engineering training standard.
PDM_METRIC_KEYS: tuple[str, ...] = FORECAST_METRIC_KEYS
DEFAULT_PDM_RESAMPLE_FREQ = "10s"
DEFAULT_PDM_ROLLING_WINDOW = 12
DEFAULT_PDM_RESAMPLE_ENABLED = False

MIN_PDM_TRAINING_ROWS = 40
MIN_PDM_POSITIVE_ROWS = 6
MIN_PDM_NEGATIVE_ROWS = 6

# Deterministic operational evidence from Buildings health bands (POC supervision).
LABEL_STRATEGY = "buildings_hvac_operational_risk_v1"

# Per-asset newest telemetry row budget for PdM inference windows.
PDM_HISTORY_ROWS_PER_ASSET = 12_000

# ---------------------------------------------------------------------------
# Artifact filename templates
# ---------------------------------------------------------------------------
# One Prophet artifact per hvac_plant (never pooled).
PROPHET_BUILDINGS_HVAC_ARTIFACT_TEMPLATE = "prophet_buildings_hvac_load_{asset_id}.pkl"
# One shared XGBoost PdM artifact for all HVAC plants (U1.13.3).
XGBOOST_BUILDINGS_HVAC_PDM_ARTIFACT_NAME = "xgboost_buildings_hvac_pdm.pkl"
