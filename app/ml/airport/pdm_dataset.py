"""Build cleaned Airport fuel-farm DataFrames for XGBoost PdM (U3.13.3).

Shared multi-FUEL panel for train; per-FUEL window for predict.
Never mixes RWY/TRM/APR assets into the PdM frame.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.ml.airport.constants import (
    AIRPORT_UTILITY_KIND,
    DEFAULT_NOMINAL_FUEL_LEVEL_PCT,
    DEFAULT_NOMINAL_POWER_DRAW_KW,
    DEFAULT_PDM_RESAMPLE_ENABLED,
    DEFAULT_PDM_RESAMPLE_FREQ,
    FUEL_FARM_ASSET_TYPE,
    PDM_METRIC_KEYS,
)
from app.ml.airport.loader import (
    load_fuel_farm_context,
    load_fuel_farm_telemetry,
    resolve_fuel_farm_asset_ids,
)
from app.ml.common import clean_nulls, resample_mean, rows_to_frame, sort_by_time


def _fuel_farm_pdm_context(db: Session, asset_id: str) -> dict[str, Any] | None:
    ctx = load_fuel_farm_context(db, asset_id)
    if ctx is None:
        return None
    raw_fuel = ctx.get("nominal_fuel_level_pct")
    raw_power = ctx.get("nominal_power_draw_kw")
    nominal_fuel = (
        float(raw_fuel)
        if isinstance(raw_fuel, (int, float))
        else DEFAULT_NOMINAL_FUEL_LEVEL_PCT
    )
    nominal_power = (
        float(raw_power)
        if isinstance(raw_power, (int, float))
        else DEFAULT_NOMINAL_POWER_DRAW_KW
    )
    return {
        "asset_id": ctx["asset_id"],
        "asset_name": ctx.get("asset_name", asset_id),
        "zone": ctx.get("zone_id", ""),
        "criticality": ctx.get("criticality") or "high",
        "asset_type": FUEL_FARM_ASSET_TYPE,
        "utility_kind": AIRPORT_UTILITY_KIND,
        "nominal_fuel_level_pct": nominal_fuel,
        "nominal_power_draw_kw": nominal_power,
    }


class AirportPdmDatasetBuilder:
    """Construct per-``fuel_farm`` panels for XGBoost training/inference."""

    TARGET_METRICS = PDM_METRIC_KEYS

    def __init__(
        self,
        db: Session,
        *,
        resample_freq: str = DEFAULT_PDM_RESAMPLE_FREQ,
    ) -> None:
        self._db = db
        self._resample_freq = resample_freq

    def build(
        self,
        *,
        asset_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 50_000,
        resample: bool = DEFAULT_PDM_RESAMPLE_ENABLED,
    ) -> pd.DataFrame:
        asset_ids, rows = load_fuel_farm_telemetry(
            self._db,
            asset_id=asset_id,
            start=start,
            end=end,
            limit=limit,
        )
        raw = rows_to_frame(rows)
        raw = clean_nulls(raw)
        raw = sort_by_time(raw)
        empty_cols = [
            "time",
            "asset_id",
            "asset_name",
            *self.TARGET_METRICS,
            "zone",
            "criticality",
            "asset_type",
            "nominal_fuel_level_pct",
            "nominal_power_draw_kw",
            "utility_kind",
        ]
        if raw.empty or not asset_ids:
            return pd.DataFrame(columns=empty_cols)

        if "quality" in raw.columns:
            quality = raw["quality"].astype(str).str.lower().str.strip()
            raw = raw[quality.isin({"good"})].copy()

        panels: list[pd.DataFrame] = []
        for aid in asset_ids:
            group = raw[raw["asset_id"] == aid]
            if group.empty:
                continue
            wide = self._pivot_asset(group, resample=resample)
            if wide.empty:
                continue
            ctx = _fuel_farm_pdm_context(self._db, str(aid)) or {}
            wide["asset_id"] = str(aid)
            wide["asset_name"] = ctx.get("asset_name", str(aid))
            wide["zone"] = ctx.get("zone", "")
            wide["criticality"] = ctx.get("criticality", "high")
            wide["asset_type"] = FUEL_FARM_ASSET_TYPE
            wide["nominal_fuel_level_pct"] = float(
                ctx.get("nominal_fuel_level_pct", DEFAULT_NOMINAL_FUEL_LEVEL_PCT)
            )
            wide["nominal_power_draw_kw"] = float(
                ctx.get("nominal_power_draw_kw", DEFAULT_NOMINAL_POWER_DRAW_KW)
            )
            wide["utility_kind"] = AIRPORT_UTILITY_KIND
            panels.append(wide)

        if not panels:
            return pd.DataFrame(columns=empty_cols)

        out = pd.concat(panels, ignore_index=True)
        return out.sort_values(["asset_id", "time"], kind="mergesort").reset_index(
            drop=True
        )

    def resolve_asset_ids(self, asset_id: str | None = None) -> list[str]:
        return resolve_fuel_farm_asset_ids(self._db, asset_id=asset_id)

    def _pivot_asset(self, group: pd.DataFrame, *, resample: bool) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for metric in self.TARGET_METRICS:
            subset = group[group["metric_key"] == metric][["recorded_at", "value"]].copy()
            if subset.empty:
                continue
            subset = sort_by_time(subset)
            subset["recorded_at"] = pd.to_datetime(subset["recorded_at"], utc=True).dt.floor(
                "s"
            )
            if resample:
                subset = resample_mean(
                    subset, freq=self._resample_freq, value_col="value"
                )
            else:
                subset = (
                    subset.sort_values("recorded_at", kind="mergesort")
                    .groupby("recorded_at", as_index=False)
                    .agg({"value": "last"})
                )
            subset = subset.rename(columns={"value": metric})
            frames.append(subset)

        if not frames:
            return pd.DataFrame()

        merged = frames[0]
        for extra in frames[1:]:
            merged = pd.merge(merged, extra, on="recorded_at", how="outer")
        merged = merged.sort_values("recorded_at", kind="mergesort")
        for col in self.TARGET_METRICS:
            if col not in merged.columns:
                merged[col] = pd.NA
            # Forward-fill within asset only — no bfill from future.
            merged[col] = merged[col].ffill()
        # Require primary fuel level present.
        merged = merged.dropna(subset=["fuel_level_pct"])
        merged = merged.rename(columns={"recorded_at": "time"})
        return merged.reset_index(drop=True)


__all__ = ["AirportPdmDatasetBuilder"]
