"""Constants for Road congestion forecast dataset foundation — Phase R5.1.

POC ASSUMPTION — NOT TRAFFIC-ENGINEERING / FORECAST-ACCURACY STANDARD.
Resample intervals and the two-hour readiness threshold follow existing Gas/Power
forecast conventions and the R5 audit recommendation — not verified field rules.
"""

from __future__ import annotations

from datetime import timedelta

ROAD_UTILITY_KIND = "road"
ROAD_SEGMENT_ASSET_TYPE = "road_segment"

# Target for future congestion forecasting (R5.2+).
TARGET_METRIC_KEY = "congestion_index"

# Candidate explanatory features — not mandatory predictors in R5.1.
FEATURE_METRIC_KEYS: tuple[str, ...] = (
    "avg_speed_kmh",
    "traffic_volume_vph",
    "lane_availability",
)

# Metrics loaded into the per-segment panel (target + feature candidates).
# surface_condition_index is intentionally excluded from the R5.1 forecast frame.
FORECAST_METRIC_KEYS: tuple[str, ...] = (TARGET_METRIC_KEY, *FEATURE_METRIC_KEYS)

METRIC_UNITS: dict[str, str] = {
    "congestion_index": "0-1",
    "avg_speed_kmh": "km/h",
    "traffic_volume_vph": "vehicles/hour",
    "lane_availability": "0-1",
}

# Telemetry quality: only explicitly good readings participate in the dataset.
# Unknown / poor / estimated flags are dropped — never silently promoted to good.
ACCEPTED_QUALITY_VALUES: frozenset[str] = frozenset({"good"})

# Dense Road simulator ticks (~5s default) → prefer 1-minute bins when span
# allows (Gas/Power forecast parity); otherwise keep second-level cadence.
PREFERRED_RESAMPLE_FREQ = "1min"
FALLBACK_RESAMPLE_FREQ = "1s"

# When observed wall-clock span reaches this, prefer minute bins (Gas/Power).
MIN_SPAN_FOR_MINUTE_RESAMPLE = timedelta(hours=2)

# R5 audit POC readiness threshold — configurable, not a quality guarantee.
MIN_SPAN_FOR_POC_READY = timedelta(hours=2)

# Soft floor so empty/near-empty panels are reported as insufficient even if
# timestamps happen to span two hours with almost no points.
MIN_RESAMPLED_POINTS_FOR_POC = 10

# Per-segment newest-window budget (Power transformer loader pattern).
HISTORY_ROWS_PER_ASSET = 50_000

DEFAULT_HISTORY_LIMIT = 100_000

# ---------------------------------------------------------------------------
# R5.2 baseline forecasting defaults
# ---------------------------------------------------------------------------
# Gas/Power Prophet defaults to 24h horizons for demand/load. Road congestion
# evolves faster and R5.1 panels are often 1s/1min dense simulator ticks —
# a configurable 1-hour horizon at 1-minute steps is the Road POC default.
# This is a POC ASSUMPTION, not a traffic-engineering standard.
DEFAULT_FORECAST_HORIZON = timedelta(hours=1)
DEFAULT_FORECAST_INTERVAL = "1min"
DEFAULT_MA_WINDOW = 12  # recent observations (~12 min at 1min cadence)

MODEL_ID_PERSISTENCE = "persistence"
MODEL_ID_MOVING_AVERAGE = "moving_average"

# Chronological evaluation (Gas/Power Prophet holdout parity).
HOLDOUT_FRACTION = 0.20
MIN_HOLDOUT_POINTS = 5
MIN_TRAIN_POINTS_FOR_EVAL = 10

# ---------------------------------------------------------------------------
# R5.3 Prophet congestion forecasting
# ---------------------------------------------------------------------------
MODEL_ID_PROPHET = "prophet"
MODEL_VERSION_ROAD_PROPHET = "road_congestion_prophet_v1"
# Supported Road Prophet artifact versions (strict load). Incomplete pickles that
# previously relied on silent defaults must be retrained.
SUPPORTED_ROAD_PROPHET_MODEL_VERSIONS: frozenset[str] = frozenset(
    {MODEL_VERSION_ROAD_PROPHET}
)
# Model-level segment ID contract (no DB). Catalog/type checks remain in loader.
ROAD_SEGMENT_ASSET_ID_PREFIX = "RD-"
# Minimum Prophet training rows (Power/Gas parity) after readiness gate.
MIN_TRAINING_POINTS_PROPHET = 10
# Filename template — one artifact per road_segment (never pooled).
PROPHET_ROAD_CONGESTION_ARTIFACT_TEMPLATE = "prophet_road_congestion_{asset_id}.pkl"
