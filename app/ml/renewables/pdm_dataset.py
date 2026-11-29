"""Build cleaned Renewables inverter DataFrames for XGBoost PdM (U2.13.3).

Shared multi-INV panel for train; per-INV window for predict.
Never mixes SOL/WT generation assets into the PdM frame.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.ml.common import clean_nulls, resample_mean, rows_to_frame, sort_by_time
from app.ml.renewables.constants import (
    DEFAULT_NOMINAL_ACTIVE_POWER_KW,
    DEFAULT_NOMINAL_INVERTER_EFFICIENCY_PCT,
    DEFAULT_PDM_RESAMPLE_ENABLED,
    DEFAULT_PDM_RESAMPLE_FREQ,
    INVERTER_STATION_ASSET_TYPE,
    PDM_METRIC_KEYS,
    RENEWABLES_UTILITY_KIND,
)
from app.ml.renewables.loader import (
    load_inverter_asset_context,
    load_inverter_telemetry,
    resolve_inverter_asset_ids,
)


def _inverter_pdm_context(db: Session, asset_id: str) -> dict[str, Any] | None:
    ctx = load_inverter_asset_context(db, asset_id)
    if ctx is None:
        return None
    raw_power = ctx.get("nominal_active_power_kw")
    raw_eff = ctx.get("nominal_inverter_efficiency_pct")
    nominal_power = (
        float(raw_power)
        if isinstance(raw_power, (int, float))
        else DEFAULT_NOMINAL_ACTIVE_POWER_KW
    )
    nominal_eff = (
        float(raw_eff)
        if isinstance(raw_eff, (int, float))
        else DEFAULT_NOMINAL_INVERTER_EFFICIENCY_PCT
    )
    return {
        "asset_id": ctx["asset_id"],
        "asset_name": ctx.get("asset_name", asset_id),
        "zone": ctx.get("zone_id", ""),
        "criticality": ctx.get("criticality") or "high",
        "asset_type": INVERTER_STATION_ASSET_TYPE,
        "utility_kind": RENEWABLES_UTILITY_KIND,
        "nominal_active_power_kw": nominal_power,
        "nominal_inverter_efficiency_pct": nominal_eff,
    }


class RenewablesPdmDatasetBuilder:
    """Construct per-``inverter_station`` panels for XGBoost training/inference."""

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
        asset_ids, rows = load_inverter_telemetry(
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
            "nominal_active_power_kw",
            "nominal_inverter_efficiency_pct",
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
            ctx = _inverter_pdm_context(self._db, str(aid)) or {}
            wide["asset_id"] = str(aid)
            wide["asset_name"] = ctx.get("asset_name", str(aid))
            wide["zone"] = ctx.get("zone", "")
            wide["criticality"] = ctx.get("criticality", "high")
            wide["asset_type"] = INVERTER_STATION_ASSET_TYPE
            wide["nominal_active_power_kw"] = float(
                ctx.get("nominal_active_power_kw", DEFAULT_NOMINAL_ACTIVE_POWER_KW)
            )
            wide["nominal_inverter_efficiency_pct"] = float(
                ctx.get(
                    "nominal_inverter_efficiency_pct",
                    DEFAULT_NOMINAL_INVERTER_EFFICIENCY_PCT,
                )
            )
            wide["utility_kind"] = RENEWABLES_UTILITY_KIND
            panels.append(wide)

        if not panels:
            return pd.DataFrame(columns=empty_cols)

        out = pd.concat(panels, ignore_index=True)
        return out.sort_values(["asset_id", "time"], kind="mergesort").reset_index(
            drop=True
        )

    def resolve_asset_ids(self, asset_id: str | None = None) -> list[str]:
        return resolve_inverter_asset_ids(self._db, asset_id=asset_id)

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
        # Require primary power present.
        merged = merged.dropna(subset=["active_power_kw"])
        merged = merged.rename(columns={"recorded_at": "time"})
        return merged.reset_index(drop=True)


__all__ = ["RenewablesPdmDatasetBuilder"]
