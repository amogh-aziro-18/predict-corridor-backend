"""Buildings HVAC feature engineering for predictive-maintenance models (U1.13.3)."""

from __future__ import annotations

import pandas as pd

from app.ml.buildings.constants import DEFAULT_PDM_ROLLING_WINDOW, PDM_METRIC_KEYS

# Explicit feature contract for buildings_hvac_pdm_xgboost_v1.
# Excludes: zone, scenario, condition, health, status, alerts, labels (leakage).
FEATURE_COLUMNS: tuple[str, ...] = (
    "time",
    "asset_id",
    "asset_name",
    "utility_kind",
    "zone",  # context only — not a model input
    "criticality",
    "asset_type",
    "nominal_power_draw_kw",
    "hvac_load_pct",
    "space_temp_c",
    "power_draw_kw",
    "hvac_load_rolling_mean",
    "hvac_load_rolling_std",
    "hvac_load_slope",
    "load_stress",
    "space_temp_rolling_mean",
    "space_temp_rolling_std",
    "space_temp_slope",
    "power_rolling_mean",
    "power_rolling_std",
    "power_slope",
    "power_deviation_frac",
)

MODEL_NUMERIC_FEATURES: tuple[str, ...] = (
    "hvac_load_pct",
    "space_temp_c",
    "power_draw_kw",
    "hvac_load_rolling_mean",
    "hvac_load_rolling_std",
    "hvac_load_slope",
    "load_stress",
    "space_temp_rolling_mean",
    "space_temp_rolling_std",
    "space_temp_slope",
    "power_rolling_mean",
    "power_rolling_std",
    "power_slope",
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
        "status",
        "alert_severity",
        "recommendation",
        "maintenance_label",
        "maintenance_label_score",
        "condition_alert_codes",
        "condition_drivers",
        "fire_panel_ok",
        "service_up",
    }
)


class BuildingsFeatureBuilder:
    """Derive PdM features from a Buildings HVAC panel (chronological per asset)."""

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
        return out.sort_values(["asset_id", "time"], kind="mergesort").reset_index(drop=True)

    def _features_for_asset(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.sort_values("time", kind="mergesort").reset_index(drop=True)
        frame["time"] = pd.to_datetime(frame["time"], utc=True)
        w = self._window

        for col in PDM_METRIC_KEYS:
            if col not in frame.columns:
                frame[col] = pd.NA
            frame[col] = pd.to_numeric(frame[col], errors="coerce")

        if "nominal_power_draw_kw" not in frame.columns:
            frame["nominal_power_draw_kw"] = 15.0
        frame["nominal_power_draw_kw"] = pd.to_numeric(
            frame["nominal_power_draw_kw"], errors="coerce"
        ).fillna(15.0)

        frame["hvac_load_rolling_mean"] = (
            frame["hvac_load_pct"].rolling(w, min_periods=1).mean()
        )
        frame["hvac_load_rolling_std"] = (
            frame["hvac_load_pct"].rolling(w, min_periods=1).std().fillna(0.0)
        )
        frame["hvac_load_slope"] = frame["hvac_load_pct"].diff().fillna(0.0)
        # Stress above LOAD_WARN spirit (80%) — POC ASSUMPTION (health.LOAD_WARN).
        frame["load_stress"] = (frame["hvac_load_rolling_mean"] - 80.0).clip(lower=0.0)

        frame["space_temp_rolling_mean"] = (
            frame["space_temp_c"].rolling(w, min_periods=1).mean()
        )
        frame["space_temp_rolling_std"] = (
            frame["space_temp_c"].rolling(w, min_periods=1).std().fillna(0.0)
        )
        frame["space_temp_slope"] = frame["space_temp_c"].diff().fillna(0.0)

        frame["power_rolling_mean"] = (
            frame["power_draw_kw"].rolling(w, min_periods=1).mean()
        )
        frame["power_rolling_std"] = (
            frame["power_draw_kw"].rolling(w, min_periods=1).std().fillna(0.0)
        )
        frame["power_slope"] = frame["power_draw_kw"].diff().fillna(0.0)
        frame["power_deviation_frac"] = (
            (frame["power_draw_kw"] - frame["nominal_power_draw_kw"]).abs()
            / frame["nominal_power_draw_kw"].clip(lower=1e-6)
        )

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
        frame["utility_kind"] = frame["utility_kind"].fillna("buildings")
        frame["asset_type"] = frame["asset_type"].fillna("hvac_plant")
        frame["criticality"] = frame["criticality"].fillna("high")

        return frame[list(FEATURE_COLUMNS)]


__all__ = [
    "FEATURE_COLUMNS",
    "FORBIDDEN_MODEL_FEATURES",
    "MODEL_CATEGORICAL_FEATURES",
    "MODEL_NUMERIC_FEATURES",
    "BuildingsFeatureBuilder",
]
