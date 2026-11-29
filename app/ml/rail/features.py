"""Rail signalling-cabin feature engineering for predictive-maintenance models (U4.13.3).

POC ASSUMPTION — NOT CENELEC / RAMS / EN 50126 / ETCS / CBTC STANDARD.
"""

from __future__ import annotations

import pandas as pd

from app.ml.rail.constants import (
    DEFAULT_NOMINAL_POWER_DRAW_KW,
    DEFAULT_PDM_ROLLING_WINDOW,
    PDM_METRIC_KEYS,
    RAIL_UTILITY_KIND,
    SIGNALLING_CABIN_ASSET_TYPE,
)

# Explicit feature contract for rail_signalling_pdm_xgboost_v1.
# Excludes: zone, scenario, condition, health, status, alerts, labels, AQI/weather.
FEATURE_COLUMNS: tuple[str, ...] = (
    "time",
    "asset_id",
    "asset_name",
    "utility_kind",
    "zone",  # context only — not a model input
    "criticality",
    "asset_type",
    "nominal_power_draw_kw",
    "power_draw_kw",
    "signal_ok",
    "interlocking_ok",
    "power_draw_rolling_mean",
    "power_draw_rolling_std",
    "power_draw_slope",
    "power_deviation_frac",
)

MODEL_NUMERIC_FEATURES: tuple[str, ...] = (
    "power_draw_kw",
    "signal_ok",
    "interlocking_ok",
    "power_draw_rolling_mean",
    "power_draw_rolling_std",
    "power_draw_slope",
    "power_deviation_frac",
    "nominal_power_draw_kw",
)

# Asset criticality only — NOT zone (avoids learning zone==C/D shortcuts).
MODEL_CATEGORICAL_FEATURES: tuple[str, ...] = ("criticality",)

FORBIDDEN_MODEL_FEATURES: frozenset[str] = frozenset(
    {
        "zone",
        "zone_id",
        "scenario",
        "scenario_name",
        "condition",
        "health",
        "health_score",
        "status",
        "alert_severity",
        "recommendation",
        "maintenance_label",
        "maintenance_label_score",
        "condition_alert_codes",
        "condition_drivers",
        "aqi",
        "us_aqi",
        "pm2_5",
        "pm10",
        "weather",
        "temperature_2m",
        "traction_load_pct",
        "voltage_kv",
        "substation_online",
        "siding_occupancy_pct",
    }
)


class RailFeatureBuilder:
    """Derive PdM features from a Rail signalling-cabin panel (chronological per asset)."""

    def __init__(self, *, window: int = DEFAULT_PDM_ROLLING_WINDOW) -> None:
        self._window = max(2, window)

    def build(self, dataset: pd.DataFrame) -> pd.DataFrame:
        if dataset is None or dataset.empty:
            return pd.DataFrame(columns=list(FEATURE_COLUMNS))

        parts: list[pd.DataFrame] = []
        for _asset_id, group in dataset.groupby("asset_id", sort=False):
            parts.append(self._features_for_asset(group.copy()))

        if not parts:
            return pd.DataFrame(columns=list(FEATURE_COLUMNS))

        out = pd.concat(parts, ignore_index=True)
        return out.sort_values(["asset_id", "time"], kind="mergesort").reset_index(
            drop=True
        )

    def _features_for_asset(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.sort_values("time", kind="mergesort").reset_index(drop=True)
        frame["time"] = pd.to_datetime(frame["time"], utc=True)
        w = self._window

        for col in PDM_METRIC_KEYS:
            if col not in frame.columns:
                frame[col] = pd.NA
            frame[col] = pd.to_numeric(frame[col], errors="coerce")

        if "nominal_power_draw_kw" not in frame.columns:
            frame["nominal_power_draw_kw"] = DEFAULT_NOMINAL_POWER_DRAW_KW
        frame["nominal_power_draw_kw"] = pd.to_numeric(
            frame["nominal_power_draw_kw"], errors="coerce"
        ).fillna(DEFAULT_NOMINAL_POWER_DRAW_KW)

        frame["power_draw_rolling_mean"] = (
            frame["power_draw_kw"].rolling(w, min_periods=1).mean()
        )
        frame["power_draw_rolling_std"] = (
            frame["power_draw_kw"].rolling(w, min_periods=1).std().fillna(0.0)
        )
        frame["power_draw_slope"] = frame["power_draw_kw"].diff().fillna(0.0)

        # Absolute relative deviation vs nominal power (overdraw or collapse).
        power_dev = (
            (frame["power_draw_kw"] - frame["nominal_power_draw_kw"]).abs()
            / frame["nominal_power_draw_kw"].clip(lower=1e-6)
        )
        frame["power_deviation_frac"] = power_dev.clip(lower=0.0)

        # Discrete ok as numeric 0/1; missing -> unknown mid (0.5) for matrix only
        # (0.5 is NOT below DISCRETE_OFFLINE, so unknown never labels offline).
        frame["signal_ok"] = frame["signal_ok"].fillna(0.5)
        frame["interlocking_ok"] = frame["interlocking_ok"].fillna(0.5)

        for col in (
            "asset_id",
            "asset_name",
            "zone",
            "criticality",
            "asset_type",
            "utility_kind",
            "time",
        ):
            if col not in frame.columns:
                frame[col] = pd.NA
        frame["utility_kind"] = frame["utility_kind"].fillna(RAIL_UTILITY_KIND)
        frame["asset_type"] = frame["asset_type"].fillna(SIGNALLING_CABIN_ASSET_TYPE)
        frame["criticality"] = frame["criticality"].fillna("high")

        return frame[list(FEATURE_COLUMNS)]


__all__ = [
    "FEATURE_COLUMNS",
    "FORBIDDEN_MODEL_FEATURES",
    "MODEL_CATEGORICAL_FEATURES",
    "MODEL_NUMERIC_FEATURES",
    "RailFeatureBuilder",
]
