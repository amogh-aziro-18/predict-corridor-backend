"""Build cleaned Buildings HVAC DataFrames for XGBoost PdM (U1.13.3).

Reuses HVAC telemetry loader / forecast metric keys. Enriches with asset
profile nominals for feature engineering. Never mixes admin/fire/util assets.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.domain.repositories import AssetRepository
from app.ml.buildings.constants import (
    BUILDINGS_UTILITY_KIND,
    DEFAULT_PDM_RESAMPLE_ENABLED,
    DEFAULT_PDM_RESAMPLE_FREQ,
    HVAC_PLANT_ASSET_TYPE,
    PDM_METRIC_KEYS,
)
from app.ml.buildings.loader import (
    load_hvac_plant_telemetry,
    resolve_hvac_plant_asset_ids,
)
from app.ml.common import clean_nulls, resample_mean, rows_to_frame, sort_by_time


def _hvac_pdm_context(db: Session, asset_id: str) -> dict[str, Any] | None:
    asset = AssetRepository(db).get(asset_id)
    if asset is None:
        return None
    if asset.utility_kind != BUILDINGS_UTILITY_KIND or asset.type != HVAC_PLANT_ASSET_TYPE:
        return None
    profile = dict(asset.profile or {}) if isinstance(asset.profile, dict) else {}
    raw_nom = profile.get("nominal_power_draw_kw")
    nominal = float(raw_nom) if isinstance(raw_nom, (int, float)) else 15.0
    return {
        "asset_id": asset.id,
        "asset_name": asset.name,
        "zone": asset.zone_id,
        "criticality": asset.criticality or "high",
        "asset_type": asset.type,
        "utility_kind": asset.utility_kind,
        "nominal_power_draw_kw": nominal,
    }


class BuildingsPdmDatasetBuilder:
    """Construct per-``hvac_plant`` panels for XGBoost training/inference."""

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
        asset_ids, rows = load_hvac_plant_telemetry(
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
            "nominal_power_draw_kw",
            "utility_kind",
        ]
        if raw.empty or not asset_ids:
            return pd.DataFrame(columns=empty_cols)

        # Quality filter — good only (parity with forecast dataset).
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
            ctx = _hvac_pdm_context(self._db, str(aid)) or {}
            wide["asset_id"] = str(aid)
            wide["asset_name"] = ctx.get("asset_name", str(aid))
            wide["zone"] = ctx.get("zone", "")
            wide["criticality"] = ctx.get("criticality", "high")
            wide["asset_type"] = HVAC_PLANT_ASSET_TYPE
            wide["nominal_power_draw_kw"] = float(ctx.get("nominal_power_draw_kw", 15.0))
            wide["utility_kind"] = BUILDINGS_UTILITY_KIND
            panels.append(wide)

        if not panels:
            return pd.DataFrame(columns=empty_cols)

        out = pd.concat(panels, ignore_index=True)
        return out.sort_values(["asset_id", "time"], kind="mergesort").reset_index(drop=True)

    def resolve_asset_ids(self, asset_id: str | None = None) -> list[str]:
        return resolve_hvac_plant_asset_ids(self._db, asset_id=asset_id)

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
            # Forward-fill within asset only — no bfill from future (Gas uses both;
            # Buildings PdM prefers past-only fill for target consistency with forecast).
            merged[col] = merged[col].ffill()
        # Require target present.
        merged = merged.dropna(subset=["hvac_load_pct"])
        merged = merged.rename(columns={"recorded_at": "time"})
        return merged.reset_index(drop=True)


__all__ = ["BuildingsPdmDatasetBuilder"]
