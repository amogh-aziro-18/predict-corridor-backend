"""Airport fuel-farm feature engineering for predictive-maintenance models (U3.13.3).

POC ASSUMPTION — NOT AIRSIDE / ICAO / FUEL-QA STANDARD.
"""

from __future__ import annotations

import pandas as pd

from app.ml.airport.constants import (
    DEFAULT_NOMINAL_FUEL_LEVEL_PCT,
    DEFAULT_NOMINAL_POWER_DRAW_KW,
    DEFAULT_PDM_ROLLING_WINDOW,
    PDM_METRIC_KEYS,
)

# Explicit feature contract for airport_fuel_farm_pdm_xgboost_v1.
# Excludes: zone, scenario, condition, health, status, alerts, labels, AQI/weather.
FEATURE_COLUMNS: tuple[str, ...] = (
    "time",
    "asset_id",
    "asset_name",
    "utility_kind",
    "zone",  # context only — not a model input
    "criticality",
    "asset_type",
    "nominal_fuel_level_pct",
    "nominal_power_draw_kw",
    "power_draw_kw",
    "fuel_level_pct",
    "fuel_system_ok",
    "fuel_level_rolling_mean",
    "fuel_level_rolling_std",
    "fuel_level_slope",
    "fuel_shortfall_frac",
    "power_draw_rolling_mean",
    "power_draw_rolling_std",
    "power_draw_slope",
    "power_deviation_frac",
)

MODEL_NUMERIC_FEATURES: tuple[str, ...] = (
    "power_draw_kw",
    "fuel_level_pct",
    "fuel_system_ok",
    "fuel_level_rolling_mean",
    "fuel_level_rolling_std",
    "fuel_level_slope",
    "fuel_shortfall_frac",
    "power_draw_rolling_mean",
    "power_draw_rolling_std",
    "power_draw_slope",
    "power_deviation_frac",
    "nominal_fuel_level_pct",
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
        "lighting_ok",
        "pump_online",
        "hvac_load_pct",
        "space_temp_c",
        "drainage_level_pct",
    }
)


class AirportFeatureBuilder:
    """Derive PdM features from an Airport fuel-farm panel (chronological per asset)."""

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

        if "nominal_fuel_level_pct" not in frame.columns:
            frame["nominal_fuel_level_pct"] = DEFAULT_NOMINAL_FUEL_LEVEL_PCT
        frame["nominal_fuel_level_pct"] = pd.to_numeric(
            frame["nominal_fuel_level_pct"], errors="coerce"
        ).fillna(DEFAULT_NOMINAL_FUEL_LEVEL_PCT)

        if "nominal_power_draw_kw" not in frame.columns:
            frame["nominal_power_draw_kw"] = DEFAULT_NOMINAL_POWER_DRAW_KW
        frame["nominal_power_draw_kw"] = pd.to_numeric(
            frame["nominal_power_draw_kw"], errors="coerce"
        ).fillna(DEFAULT_NOMINAL_POWER_DRAW_KW)

        frame["fuel_level_rolling_mean"] = (
            frame["fuel_level_pct"].rolling(w, min_periods=1).mean()
        )
        frame["fuel_level_rolling_std"] = (
            frame["fuel_level_pct"].rolling(w, min_periods=1).std().fillna(0.0)
        )
        frame["fuel_level_slope"] = frame["fuel_level_pct"].diff().fillna(0.0)

        # Fuel shortfall vs nominal (fraction missing when below nominal).
        shortfall = (
            frame["nominal_fuel_level_pct"] - frame["fuel_level_pct"]
        ) / frame["nominal_fuel_level_pct"].clip(lower=1e-6)
        frame["fuel_shortfall_frac"] = shortfall.clip(lower=0.0)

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

        # Discrete ok as numeric 0/1-ish; missing → unknown mid (0.5) for matrix only.
        frame["fuel_system_ok"] = frame["fuel_system_ok"].fillna(0.5)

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
        frame["utility_kind"] = frame["utility_kind"].fillna("airport")
        frame["asset_type"] = frame["asset_type"].fillna("fuel_farm")
        frame["criticality"] = frame["criticality"].fillna("high")

        return frame[list(FEATURE_COLUMNS)]


__all__ = [
    "FEATURE_COLUMNS",
    "FORBIDDEN_MODEL_FEATURES",
    "MODEL_CATEGORICAL_FEATURES",
    "MODEL_NUMERIC_FEATURES",
    "AirportFeatureBuilder",
]
