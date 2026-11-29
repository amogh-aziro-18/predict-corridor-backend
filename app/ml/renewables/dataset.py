"""Build per-generation Renewables panels from PostgreSQL telemetry.

Phase U2.13.1 — chronological preparation + readiness reporting only.
Does not train or infer models. Does not invent readings.
Does not back-fill from future observations (no bfill).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.ml.common import clean_nulls, resample_mean, rows_to_frame, sort_by_time
from app.ml.renewables.constants import (
    ACCEPTED_QUALITY_VALUES,
    FALLBACK_RESAMPLE_FREQ,
    FEATURE_METRIC_KEYS,
    FORECAST_METRIC_KEYS,
    METRIC_UNITS,
    MIN_RESAMPLED_POINTS_FOR_POC,
    MIN_SPAN_FOR_MINUTE_RESAMPLE,
    MIN_SPAN_FOR_POC_READY,
    PREFERRED_RESAMPLE_FREQ,
    RENEWABLES_UTILITY_KIND,
    TARGET_METRIC_KEY,
)
from app.ml.renewables.loader import (
    load_generation_asset_context,
    load_generation_telemetry,
    resolve_generation_asset_ids,
)

_PANEL_COLUMNS: list[str] = [
    "time",
    "asset_id",
    "asset_name",
    "zone_id",
    "utility_kind",
    "asset_type",
    *FORECAST_METRIC_KEYS,
]


@dataclass(frozen=True)
class RenewablesGenerationDataReadiness:
    """Structured readiness summary for one solar_array / wind_turbine asset."""

    asset_id: str
    zone_id: str | None
    asset_type: str | None
    first_observed_at: datetime | None
    last_observed_at: datetime | None
    raw_reading_count: int
    resampled_observation_count: int
    missing_data_pct: float
    sampling_interval: str
    sufficient_history: bool
    observed_span_seconds: float
    readiness_threshold_seconds: float
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("first_observed_at", "last_observed_at"):
            value = payload.get(key)
            if isinstance(value, datetime):
                payload[key] = value.isoformat()
        return payload


class RenewablesGenerationDatasetBuilder:
    """
    Construct per-``solar_array`` / ``wind_turbine`` panels for future
    ``active_power_kw`` forecasting.

    Series definition (per asset)::

        columns = time, active_power_kw (target), solar_irradiance_wm2,
                  wind_speed_ms, energy_today_kwh (+ context)

    Assets are never mixed into a single summed series.
    Inverter stations are excluded.
    """

    TARGET_METRIC = TARGET_METRIC_KEY
    FEATURE_METRICS = FEATURE_METRIC_KEYS
    FORECAST_METRICS = FORECAST_METRIC_KEYS

    def __init__(
        self,
        db: Session,
        *,
        readiness_threshold: timedelta = MIN_SPAN_FOR_POC_READY,
        preferred_resample_freq: str = PREFERRED_RESAMPLE_FREQ,
        fallback_resample_freq: str = FALLBACK_RESAMPLE_FREQ,
    ) -> None:
        self._db = db
        self._readiness_threshold = readiness_threshold
        self._preferred_freq = preferred_resample_freq
        self._fallback_freq = fallback_resample_freq

    def build(
        self,
        *,
        asset_id: str | None = None,
        zone_id: str | None = None,
        asset_type: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 100_000,
        resample: bool = True,
    ) -> pd.DataFrame:
        """Return a chronologically sorted multi-asset panel (empty-safe)."""
        asset_ids, rows = load_generation_telemetry(
            self._db,
            asset_id=asset_id,
            zone_id=zone_id,
            asset_type=asset_type,
            start=start,
            end=end,
            limit=limit,
        )
        raw = self._prepare_raw_frame(rows)
        if raw.empty or not asset_ids:
            return pd.DataFrame(columns=_PANEL_COLUMNS)

        panels: list[pd.DataFrame] = []
        for aid in asset_ids:
            group = raw[raw["asset_id"] == aid]
            if group.empty:
                continue
            freq = self._choose_freq(group) if resample else None
            wide = self._pivot_asset(group, resample=resample, freq=freq)
            if wide.empty:
                continue
            ctx = load_generation_asset_context(self._db, str(aid)) or {}
            wide["asset_id"] = str(aid)
            wide["asset_name"] = ctx.get("asset_name", str(aid))
            wide["zone_id"] = ctx.get("zone_id")
            wide["utility_kind"] = RENEWABLES_UTILITY_KIND
            wide["asset_type"] = ctx.get("asset_type")
            panels.append(wide)

        if not panels:
            return pd.DataFrame(columns=_PANEL_COLUMNS)

        out = pd.concat(panels, ignore_index=True)
        out = out.sort_values(["asset_id", "time"], kind="mergesort").reset_index(drop=True)
        return out[_PANEL_COLUMNS]

    def readiness_report(
        self,
        *,
        asset_id: str | None = None,
        zone_id: str | None = None,
        asset_type: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 100_000,
        resample: bool = True,
    ) -> list[RenewablesGenerationDataReadiness]:
        """
        Per-generation-asset data readiness summaries.

        ``sufficient_history`` is True only when observed span meets the
        configurable POC threshold **and** enough resampled target points exist.
        This is a data-volume gate — not a claim of forecast quality.
        """
        asset_ids = resolve_generation_asset_ids(
            self._db, zone_id=zone_id, asset_id=asset_id, asset_type=asset_type
        )
        _, rows = load_generation_telemetry(
            self._db,
            asset_id=asset_id,
            zone_id=zone_id,
            asset_type=asset_type,
            start=start,
            end=end,
            limit=limit,
        )
        raw = self._prepare_raw_frame(rows)
        threshold_seconds = float(self._readiness_threshold.total_seconds())
        reports: list[RenewablesGenerationDataReadiness] = []

        for aid in asset_ids:
            ctx = load_generation_asset_context(self._db, aid) or {}
            group = raw[raw["asset_id"] == aid] if not raw.empty else raw
            reports.append(
                self._readiness_for_asset(
                    asset_id=aid,
                    zone_id=ctx.get("zone_id"),
                    asset_type=ctx.get("asset_type"),
                    group=group,
                    resample=resample,
                    threshold_seconds=threshold_seconds,
                )
            )

        if asset_id is not None and not asset_ids:
            reports.append(
                RenewablesGenerationDataReadiness(
                    asset_id=asset_id,
                    zone_id=zone_id,
                    asset_type=asset_type,
                    first_observed_at=None,
                    last_observed_at=None,
                    raw_reading_count=0,
                    resampled_observation_count=0,
                    missing_data_pct=100.0,
                    sampling_interval=self._fallback_freq,
                    sufficient_history=False,
                    observed_span_seconds=0.0,
                    readiness_threshold_seconds=threshold_seconds,
                    explanation=(
                        f"Asset {asset_id!r} is not an eligible Renewables generation "
                        f"asset (wrong utility, type, SOL-/WT- prefix, zone filter, "
                        f"INV/inverter excluded, or missing)."
                    ),
                )
            )

        return reports

    def _prepare_raw_frame(self, rows: list[dict[str, Any]]) -> pd.DataFrame:
        raw = rows_to_frame(rows)
        raw = clean_nulls(raw)
        if raw.empty:
            return raw
        raw = raw[raw["metric_key"].isin(FORECAST_METRIC_KEYS)].copy()
        if "quality" not in raw.columns:
            return raw.iloc[0:0].copy()
        quality = raw["quality"].astype(str).str.lower().str.strip()
        raw = raw[quality.isin(ACCEPTED_QUALITY_VALUES)].copy()
        raw = sort_by_time(raw)
        raw["recorded_at"] = pd.to_datetime(raw["recorded_at"], utc=True)
        # Align dense simulator ticks that differ by milliseconds.
        raw["recorded_at"] = raw["recorded_at"].dt.floor("s")
        return raw.reset_index(drop=True)

    def _pivot_asset(
        self,
        group: pd.DataFrame,
        *,
        resample: bool,
        freq: str | None,
    ) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for metric in FORECAST_METRIC_KEYS:
            subset = group[group["metric_key"] == metric][["recorded_at", "value"]].copy()
            if subset.empty:
                continue
            subset = sort_by_time(subset)
            # Duplicate timestamps at the same second → mean (no invented times).
            subset = subset.groupby("recorded_at", as_index=False)["value"].mean()
            if resample and freq:
                subset = resample_mean(subset, freq=freq, value_col="value")
            subset = subset.rename(columns={"value": metric})
            frames.append(subset)

        if not frames:
            return pd.DataFrame()

        merged = frames[0]
        for extra in frames[1:]:
            merged = pd.merge(merged, extra, on="recorded_at", how="outer")
        merged = merged.sort_values("recorded_at", kind="mergesort").reset_index(drop=True)

        for col in FORECAST_METRIC_KEYS:
            if col not in merged.columns:
                merged[col] = pd.NA

        # Forward-fill features from past only — never bfill (future leakage).
        feature_cols = [c for c in FEATURE_METRIC_KEYS if c in merged.columns]
        if feature_cols:
            merged[feature_cols] = merged[feature_cols].ffill()

        # Keep rows with an observed (or resampled) target only — do not invent target.
        merged = merged.dropna(subset=[TARGET_METRIC_KEY]).copy()
        merged = merged.rename(columns={"recorded_at": "time"})
        return merged.reset_index(drop=True)

    def _choose_freq(self, group: pd.DataFrame) -> str:
        span = _span_seconds(group)
        if span >= MIN_SPAN_FOR_MINUTE_RESAMPLE.total_seconds():
            return self._preferred_freq
        return self._fallback_freq

    def _readiness_for_asset(
        self,
        *,
        asset_id: str,
        zone_id: str | None,
        asset_type: str | None,
        group: pd.DataFrame,
        resample: bool,
        threshold_seconds: float,
    ) -> RenewablesGenerationDataReadiness:
        raw_count = int(len(group)) if group is not None and not group.empty else 0
        if raw_count == 0:
            return RenewablesGenerationDataReadiness(
                asset_id=asset_id,
                zone_id=zone_id,
                asset_type=asset_type,
                first_observed_at=None,
                last_observed_at=None,
                raw_reading_count=0,
                resampled_observation_count=0,
                missing_data_pct=100.0,
                sampling_interval=self._fallback_freq,
                sufficient_history=False,
                observed_span_seconds=0.0,
                readiness_threshold_seconds=threshold_seconds,
                explanation=(
                    "No accepted-quality Renewables generation telemetry for forecast "
                    "metrics. Run the Renewables simulator to accumulate history."
                ),
            )

        freq = self._choose_freq(group) if resample else self._fallback_freq
        first_ts = pd.to_datetime(group["recorded_at"], utc=True).min().to_pydatetime()
        last_ts = pd.to_datetime(group["recorded_at"], utc=True).max().to_pydatetime()
        if first_ts.tzinfo is None:
            first_ts = first_ts.replace(tzinfo=timezone.utc)
        if last_ts.tzinfo is None:
            last_ts = last_ts.replace(tzinfo=timezone.utc)

        span = _span_seconds(group)
        wide = self._pivot_asset(group, resample=resample, freq=freq if resample else None)
        resampled_count = int(len(wide))

        missing_pct = _missing_data_pct(
            group=group,
            wide=wide,
            freq=freq if resample else None,
            first_ts=first_ts,
            last_ts=last_ts,
            resample=resample,
        )

        sufficient = (
            span >= threshold_seconds and resampled_count >= MIN_RESAMPLED_POINTS_FOR_POC
        )
        if sufficient:
            explanation = (
                f"Observed span {span:.0f}s meets the POC readiness threshold "
                f"({threshold_seconds:.0f}s) with {resampled_count} resampled "
                f"target observations at interval {freq!r}. This does not guarantee "
                f"forecast quality (synthetic / short-horizon caveats still apply)."
            )
        elif span < threshold_seconds:
            explanation = (
                f"Insufficient history: observed span {span:.0f}s is below the POC "
                f"readiness threshold of {threshold_seconds:.0f}s "
                f"({threshold_seconds / 3600:.1f} hours). Accumulate more Renewables "
                f"simulator telemetry before training experiments."
            )
        else:
            explanation = (
                f"Observed span {span:.0f}s meets the wall-clock threshold, but only "
                f"{resampled_count} resampled target points are available "
                f"(need at least {MIN_RESAMPLED_POINTS_FOR_POC})."
            )

        return RenewablesGenerationDataReadiness(
            asset_id=asset_id,
            zone_id=zone_id,
            asset_type=asset_type,
            first_observed_at=first_ts,
            last_observed_at=last_ts,
            raw_reading_count=raw_count,
            resampled_observation_count=resampled_count,
            missing_data_pct=round(float(missing_pct), 3),
            sampling_interval=freq,
            sufficient_history=sufficient,
            observed_span_seconds=float(span),
            readiness_threshold_seconds=threshold_seconds,
            explanation=explanation,
        )


def _span_seconds(frame: pd.DataFrame) -> float:
    if frame is None or frame.empty:
        return 0.0
    col = "recorded_at" if "recorded_at" in frame.columns else "time"
    if col not in frame.columns or len(frame) < 2:
        return 0.0
    times = pd.to_datetime(frame[col], utc=True, errors="coerce").dropna()
    if len(times) < 2:
        return 0.0
    return float((times.max() - times.min()).total_seconds())


def _missing_data_pct(
    *,
    group: pd.DataFrame,
    wide: pd.DataFrame,
    freq: str | None,
    first_ts: datetime,
    last_ts: datetime,
    resample: bool,
) -> float:
    """
    Estimate missingness of the target series on the regular sampling grid.

    When resampling, compare expected bins in [first, last] at ``freq`` against
    rows with a non-null target. Without resampling, use second-level unique
    raw target timestamps vs unique raw seconds that have any metric.
    """
    if first_ts is None or last_ts is None or last_ts < first_ts:
        return 100.0

    if resample and freq:
        expected_index = pd.date_range(start=first_ts, end=last_ts, freq=freq, tz="UTC")
        expected = max(1, len(expected_index))
        observed = int(len(wide)) if wide is not None and not wide.empty else 0
        missing = max(0, expected - observed)
        return 100.0 * float(missing) / float(expected)

    seconds = pd.to_datetime(group["recorded_at"], utc=True).dt.floor("s")
    any_seconds = set(seconds.tolist())
    target_seconds = set(
        seconds[group["metric_key"] == TARGET_METRIC_KEY].tolist()
    )
    if not any_seconds:
        return 100.0
    missing = len(any_seconds - target_seconds)
    return 100.0 * float(missing) / float(len(any_seconds))


def metric_units() -> dict[str, str]:
    """Catalog units for forecast metrics (immutable copy)."""
    return dict(METRIC_UNITS)


__all__ = [
    "RenewablesGenerationDataReadiness",
    "RenewablesGenerationDatasetBuilder",
    "metric_units",
]
