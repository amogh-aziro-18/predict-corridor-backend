"""Constants for Rail traction-load ML dataset foundation — Phase U4.13.1.

POC ASSUMPTION — NOT CENELEC / RAMS / EN 50126 / ETCS / CBTC STANDARD.
Resample intervals and the two-hour readiness threshold follow Buildings /
Airport forecast conventions (DOMAIN_CONTRACT §12) — not verified railway rules.
"""

from __future__ import annotations

from datetime import timedelta

RAIL_UTILITY_KIND = "rail"
TRACTION_SUBSTATION_ASSET_TYPE = "traction_substation"
# Model-level traction ID contract (no DB). Catalog/type checks remain in loader.
TRACTION_SUBSTATION_ASSET_ID_PREFIX = "TRAC-"

# Target for future traction load forecasting (U4.13.2+).
TARGET_METRIC_KEY = "traction_load_pct"

# Candidate explanatory features — not mandatory predictors in U4.13.1.
# DOMAIN_CONTRACT §12 — continuous traction context only.
FEATURE_METRIC_KEYS: tuple[str, ...] = (
    "power_draw_kw",
    "voltage_kv",
)

# Metrics loaded into the per-TRAC panel (target + feature candidates).
# signal_ok / interlocking_ok / substation_online / AQI intentionally excluded
# (DOMAIN_CONTRACT §12 OOS for forecast panel).
FORECAST_METRIC_KEYS: tuple[str, ...] = (TARGET_METRIC_KEY, *FEATURE_METRIC_KEYS)

METRIC_UNITS: dict[str, str] = {
    "traction_load_pct": "%",
    "power_draw_kw": "kW",
    "voltage_kv": "kV",
}

# Telemetry quality: only explicitly good readings participate in the dataset.
# Unknown / poor / estimated flags are dropped — never silently promoted to good.
ACCEPTED_QUALITY_VALUES: frozenset[str] = frozenset({"good"})

# Dense Rail simulator ticks → prefer 1-minute bins when span allows
# (Buildings/Airport/Road forecast parity); otherwise keep second-level cadence.
PREFERRED_RESAMPLE_FREQ = "1min"
FALLBACK_RESAMPLE_FREQ = "1s"

# When observed wall-clock span reaches this, prefer minute bins.
MIN_SPAN_FOR_MINUTE_RESAMPLE = timedelta(hours=2)

# U4.13.1 POC readiness threshold — Buildings/Airport peer; configurable, not a quality guarantee.
MIN_SPAN_FOR_POC_READY = timedelta(hours=2)

# Soft floor so empty/near-empty panels are reported as insufficient even if
# timestamps happen to span two hours with almost no points.
MIN_RESAMPLED_POINTS_FOR_POC = 10

# Per-TRAC newest-window budget (Airport / Buildings loader pattern).
HISTORY_ROWS_PER_ASSET = 50_000

DEFAULT_HISTORY_LIMIT = 100_000

# ---------------------------------------------------------------------------
# U4.13.2 forecast defaults (constants only — train/APIs in U4.13.2)
# ---------------------------------------------------------------------------
# Buildings/Airport-like short horizon: dense sim ticks benefit from 1h @ 1min.
# POC ASSUMPTION — not a railway forecast-accuracy / CENELEC standard.
DEFAULT_FORECAST_HORIZON = timedelta(hours=1)
DEFAULT_FORECAST_INTERVAL = "1min"

MODEL_ID_PROPHET = "prophet"
MODEL_ID_PERSISTENCE = "persistence"
MODEL_ID_XGBOOST = "xgboost"
MODEL_VERSION_RAIL_PROPHET = "rail_traction_load_prophet_v1"
SUPPORTED_RAIL_PROPHET_MODEL_VERSIONS: frozenset[str] = frozenset(
    {MODEL_VERSION_RAIL_PROPHET}
)
MODEL_VERSION_RAIL_XGBOOST = "rail_signalling_pdm_xgboost_v1"
SUPPORTED_RAIL_XGBOOST_MODEL_VERSIONS: frozenset[str] = frozenset(
    {MODEL_VERSION_RAIL_XGBOOST}
)

# Minimum Prophet training rows (Buildings/Airport parity) after readiness gate.
MIN_TRAINING_POINTS_PROPHET = 10

# Chronological evaluation (Airport/Road Prophet holdout parity).
HOLDOUT_FRACTION = 0.20
MIN_HOLDOUT_POINTS = 5

# Traction load POC clamp band (percent).
TRACTION_LOAD_LOW = 0.0
TRACTION_LOAD_HIGH = 100.0

# ---------------------------------------------------------------------------
# U4.13.3 XGBoost PdM stubs — signalling_cabin only (SIG-*) — names/constants only
# ---------------------------------------------------------------------------
SIGNALLING_CABIN_ASSET_TYPE = "signalling_cabin"
SIGNALLING_CABIN_ASSET_ID_PREFIX = "SIG-"
# PdM evidence keys (not forecast targets — DOMAIN_CONTRACT §12).
PDM_METRIC_KEYS: tuple[str, ...] = (
    "power_draw_kw",
    "signal_ok",
    "interlocking_ok",
)
PDM_METRIC_UNITS: dict[str, str] = {
    "power_draw_kw": "kW",
    "signal_ok": "flag",
    "interlocking_ok": "flag",
}
# Fallback when a SIG-* profile lacks nominal_power_draw_kw (seed ~10.5–12 kW; POC).
DEFAULT_NOMINAL_POWER_DRAW_KW = 12.0
DEFAULT_PDM_RESAMPLE_FREQ = "10s"
DEFAULT_PDM_ROLLING_WINDOW = 12
DEFAULT_PDM_RESAMPLE_ENABLED = False
MIN_PDM_TRAINING_ROWS = 40
MIN_PDM_POSITIVE_ROWS = 6
MIN_PDM_NEGATIVE_ROWS = 6
# POC ASSUMPTION — operational-risk score threshold (Airport/Buildings score≥5 parity).
PDM_LABEL_SCORE_THRESHOLD = 5
LABEL_STRATEGY = "rail_signalling_operational_risk_v1"
PDM_HISTORY_ROWS_PER_ASSET = 12_000

# ---------------------------------------------------------------------------
# Artifact filename templates (named now; not written in U4.13.1)
# ---------------------------------------------------------------------------
# One Prophet artifact per traction_substation (never pooled).
PROPHET_RAIL_TRACTION_LOAD_ARTIFACT_TEMPLATE = (
    "prophet_rail_traction_load_{asset_id}.pkl"
)
# One shared XGBoost PdM artifact for all signalling cabins (U4.13.3).
XGBOOST_RAIL_SIGNALLING_PDM_ARTIFACT_NAME = "xgboost_rail_signalling_pdm.pkl"
