"""Renewables inverter feature engineering for predictive-maintenance models (U2.13.3)."""

from __future__ import annotations

import pandas as pd

from app.ml.renewables.constants import (
    DEFAULT_NOMINAL_ACTIVE_POWER_KW,
    DEFAULT_NOMINAL_INVERTER_EFFICIENCY_PCT,
    DEFAULT_PDM_ROLLING_WINDOW,
    PDM_METRIC_KEYS,
)

# Explicit feature contract for renewables_inverter_pdm_xgboost_v1.
# Excludes: zone, scenario, condition, health, status, alerts, labels, AQI/weather.
FEATURE_COLUMNS: tuple[str, ...] = (
    "time",
    "asset_id",
    "asset_name",
    "utility_kind",
    "zone",  # context only — not a model input
    "criticality",
    "asset_type",
    "nominal_active_power_kw",
    "nominal_inverter_efficiency_pct",
    "active_power_kw",
    "inverter_efficiency_pct",
    "inverter_online",
    "active_power_rolling_mean",
    "active_power_rolling_std",
    "active_power_slope",
    "power_shortfall_frac",
    "efficiency_rolling_mean",
    "efficiency_rolling_std",
    "efficiency_slope",
    "efficiency_drop_pp",
)

MODEL_NUMERIC_FEATURES: tuple[str, ...] = (
    "active_power_kw",
    "inverter_efficiency_pct",
    "inverter_online",
    "active_power_rolling_mean",
    "active_power_rolling_std",
    "active_power_slope",
    "power_shortfall_frac",
    "efficiency_rolling_mean",
    "efficiency_rolling_std",
    "efficiency_slope",
    "efficiency_drop_pp",
    "nominal_active_power_kw",
    "nominal_inverter_efficiency_pct",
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
        "solar_irradiance_wm2",
        "wind_speed_ms",
        "energy_today_kwh",
    }
)


class RenewablesFeatureBuilder:
    """Derive PdM features from a Renewables inverter panel (chronological per asset)."""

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

        if "nominal_active_power_kw" not in frame.columns:
            frame["nominal_active_power_kw"] = DEFAULT_NOMINAL_ACTIVE_POWER_KW
        frame["nominal_active_power_kw"] = pd.to_numeric(
            frame["nominal_active_power_kw"], errors="coerce"
        ).fillna(DEFAULT_NOMINAL_ACTIVE_POWER_KW)

        if "nominal_inverter_efficiency_pct" not in frame.columns:
            frame["nominal_inverter_efficiency_pct"] = (
                DEFAULT_NOMINAL_INVERTER_EFFICIENCY_PCT
            )
        frame["nominal_inverter_efficiency_pct"] = pd.to_numeric(
            frame["nominal_inverter_efficiency_pct"], errors="coerce"
        ).fillna(DEFAULT_NOMINAL_INVERTER_EFFICIENCY_PCT)

        frame["active_power_rolling_mean"] = (
            frame["active_power_kw"].rolling(w, min_periods=1).mean()
        )
        frame["active_power_rolling_std"] = (
            frame["active_power_kw"].rolling(w, min_periods=1).std().fillna(0.0)
        )
        frame["active_power_slope"] = frame["active_power_kw"].diff().fillna(0.0)

        # Generation shortfall vs nominal (fraction missing when below nominal).
        shortfall = (
            frame["nominal_active_power_kw"] - frame["active_power_kw"]
        ) / frame["nominal_active_power_kw"].clip(lower=1e-6)
        frame["power_shortfall_frac"] = shortfall.clip(lower=0.0)

        frame["efficiency_rolling_mean"] = (
            frame["inverter_efficiency_pct"].rolling(w, min_periods=1).mean()
        )
        frame["efficiency_rolling_std"] = (
            frame["inverter_efficiency_pct"].rolling(w, min_periods=1).std().fillna(0.0)
        )
        frame["efficiency_slope"] = frame["inverter_efficiency_pct"].diff().fillna(0.0)
        drop = (
            frame["nominal_inverter_efficiency_pct"] - frame["inverter_efficiency_pct"]
        )
        frame["efficiency_drop_pp"] = drop.clip(lower=0.0)

        # Online as numeric 0/1-ish; missing → treat as unknown mid (0.5) for matrix only.
        frame["inverter_online"] = frame["inverter_online"].fillna(0.5)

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
        frame["utility_kind"] = frame["utility_kind"].fillna("renewables")
        frame["asset_type"] = frame["asset_type"].fillna("inverter_station")
        frame["criticality"] = frame["criticality"].fillna("high")

        return frame[list(FEATURE_COLUMNS)]


__all__ = [
    "FEATURE_COLUMNS",
    "FORBIDDEN_MODEL_FEATURES",
    "MODEL_CATEGORICAL_FEATURES",
    "MODEL_NUMERIC_FEATURES",
    "RenewablesFeatureBuilder",
]
