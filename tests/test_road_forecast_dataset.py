"""Phase R5.1 — Road congestion forecast dataset foundation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd

from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.ml.road.constants import (
    ACCEPTED_QUALITY_VALUES,
    FALLBACK_RESAMPLE_FREQ,
    FEATURE_METRIC_KEYS,
    FORECAST_METRIC_KEYS,
    METRIC_UNITS,
    MIN_SPAN_FOR_POC_READY,
    PREFERRED_RESAMPLE_FREQ,
    ROAD_SEGMENT_ASSET_TYPE,
    ROAD_UTILITY_KIND,
    TARGET_METRIC_KEY,
)
from app.ml.road.dataset import RoadCongestionDatasetBuilder, metric_units
from app.ml.road.loader import (
    load_road_segment_telemetry,
    resolve_road_segment_asset_ids,
)
from app.utilities.road.seed_catalog import ROAD_ASSET_IDS


def _ts(minute: int, second: int = 0) -> datetime:
    return datetime(2026, 11, 3, 12, minute, second, tzinfo=timezone.utc)


def _raw_rows_for_segment(
    asset_id: str,
    *,
    n: int = 12,
    start: datetime | None = None,
    quality: str = "good",
    include_features: bool = True,
) -> list[dict]:
    start = start or _ts(0)
    rows: list[dict] = []
    metrics = list(FORECAST_METRIC_KEYS) if include_features else [TARGET_METRIC_KEY]
    for i in range(n):
        recorded = start + timedelta(seconds=i * 5)
        for metric in metrics:
            if metric == TARGET_METRIC_KEY:
                value = 0.20 + i * 0.01
            elif metric == "avg_speed_kmh":
                value = 48.0 - i * 0.2
            elif metric == "traffic_volume_vph":
                value = 900.0 + i * 5.0
            else:
                value = 1.0
            rows.append(
                {
                    "id": f"{asset_id}-{metric}-{i}",
                    "sensor_id": f"SNS-{asset_id}-{metric}",
                    "asset_id": asset_id,
                    "asset_name": asset_id,
                    "metric_key": metric,
                    "value": value,
                    "unit": METRIC_UNITS[metric],
                    "quality": quality,
                    "recorded_at": recorded,
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Catalog / constants
# ---------------------------------------------------------------------------


def test_forecast_metric_keys_and_units() -> None:
    assert TARGET_METRIC_KEY == "congestion_index"
    assert FORECAST_METRIC_KEYS == (
        "congestion_index",
        "avg_speed_kmh",
        "traffic_volume_vph",
        "lane_availability",
    )
    assert FEATURE_METRIC_KEYS == (
        "avg_speed_kmh",
        "traffic_volume_vph",
        "lane_availability",
    )
    assert "surface_condition_index" not in FORECAST_METRIC_KEYS
    assert metric_units() == METRIC_UNITS
    assert METRIC_UNITS["congestion_index"] == "0-1"
    assert METRIC_UNITS["avg_speed_kmh"] == "km/h"
    assert METRIC_UNITS["traffic_volume_vph"] == "vehicles/hour"
    assert METRIC_UNITS["lane_availability"] == "0-1"
    assert ACCEPTED_QUALITY_VALUES == frozenset({"good"})
    assert MIN_SPAN_FOR_POC_READY == timedelta(hours=2)
    assert PREFERRED_RESAMPLE_FREQ == "1min"
    assert FALLBACK_RESAMPLE_FREQ == "1s"


# ---------------------------------------------------------------------------
# Loader: Road-only / segment-only / zones
# ---------------------------------------------------------------------------


def test_resolve_road_segments_excludes_junctions_and_covers_four_zones() -> None:
    from app.domain.models import Asset

    seed_all()
    db = SessionLocal()
    try:
        ids = resolve_road_segment_asset_ids(db)
        assert set(ids) == {"RD-A-01", "RD-B-01", "RD-C-01", "RD-D-01"}
        assert "JCT-A-01" not in ids
        assert set(ids).issubset(set(ROAD_ASSET_IDS))

        zones = {a.zone_id for a in db.query(Asset).filter(Asset.id.in_(ids)).all()}
        assert zones == {"zone-a", "zone-b", "zone-c", "zone-d"}
        assert resolve_road_segment_asset_ids(db, asset_id="JCT-A-01") == []
        assert resolve_road_segment_asset_ids(db, asset_id="POP-A-01") == []
        assert resolve_road_segment_asset_ids(db, zone_id="zone-c") == ["RD-C-01"]
    finally:
        db.close()


def test_loader_passes_road_utility_and_segment_metrics_only() -> None:
    seed_all()
    db = SessionLocal()
    try:
        captured: list[dict] = []

        def fake_history_rows(self, **kwargs):  # type: ignore[no-untyped-def]
            captured.append(kwargs)
            return []

        with patch(
            "app.ml.road.loader.TelemetryRepository.history_rows",
            new=fake_history_rows,
        ):
            asset_ids, rows = load_road_segment_telemetry(db)
        assert asset_ids == ["RD-A-01", "RD-B-01", "RD-C-01", "RD-D-01"]
        assert rows == []
        assert len(captured) == 4
        for kwargs in captured:
            assert kwargs["utility_kind"] == ROAD_UTILITY_KIND
            assert set(kwargs["metric_keys"]) == set(FORECAST_METRIC_KEYS)
            assert "surface_condition_index" not in kwargs["metric_keys"]
            assert kwargs["asset_id"].startswith("RD-")
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Dataset preparation (synthetic — no DB writes)
# ---------------------------------------------------------------------------


def test_prepare_raw_frame_filters_poor_quality_and_normalizes_utc() -> None:
    db = MagicMock()
    builder = RoadCongestionDatasetBuilder(db)
    naive = datetime(2026, 11, 3, 12, 0, 0)  # naive → UTC via rows_to_frame/path
    rows = [
        {
            "asset_id": "RD-A-01",
            "metric_key": "congestion_index",
            "value": 0.3,
            "unit": "0-1",
            "quality": "good",
            "recorded_at": naive,
        },
        {
            "asset_id": "RD-A-01",
            "metric_key": "congestion_index",
            "value": 0.9,
            "unit": "0-1",
            "quality": "bad",
            "recorded_at": naive + timedelta(seconds=5),
        },
        {
            "asset_id": "RD-A-01",
            "metric_key": "congestion_index",
            "value": 0.4,
            "unit": "0-1",
            "quality": "uncertain",
            "recorded_at": naive + timedelta(seconds=10),
        },
    ]
    frame = builder._prepare_raw_frame(rows)
    assert len(frame) == 1
    assert float(frame.iloc[0]["value"]) == 0.3
    assert str(frame.iloc[0]["recorded_at"].tzinfo) is not None
    assert frame.iloc[0]["recorded_at"].tzinfo is not None


def test_duplicate_timestamps_are_averaged_not_invented() -> None:
    db = MagicMock()
    builder = RoadCongestionDatasetBuilder(db)
    ts = _ts(0)
    group = pd.DataFrame(
        {
            "recorded_at": [ts, ts, ts + timedelta(seconds=5)],
            "metric_key": ["congestion_index"] * 3,
            "value": [0.20, 0.40, 0.50],
            "asset_id": ["RD-A-01"] * 3,
            "quality": ["good"] * 3,
        }
    )
    group["recorded_at"] = pd.to_datetime(group["recorded_at"], utc=True)
    wide = builder._pivot_asset(group, resample=False, freq=None)
    assert len(wide) == 2
    first = wide.iloc[0]
    assert abs(float(first["congestion_index"]) - 0.30) < 1e-9


def test_no_future_feature_backfill() -> None:
    """Feature values must not leak from the future into earlier timestamps."""
    db = MagicMock()
    builder = RoadCongestionDatasetBuilder(db)
    t0 = _ts(0)
    rows = []
    for i in range(5):
        rows.append(
            {
                "recorded_at": t0 + timedelta(seconds=i),
                "metric_key": "congestion_index",
                "value": 0.25 + i * 0.01,
            }
        )
    # Speed appears only from t=3 onward.
    for i in range(3, 5):
        rows.append(
            {
                "recorded_at": t0 + timedelta(seconds=i),
                "metric_key": "avg_speed_kmh",
                "value": 40.0 + i,
            }
        )
    group = pd.DataFrame(rows)
    group["recorded_at"] = pd.to_datetime(group["recorded_at"], utc=True)
    wide = builder._pivot_asset(group, resample=False, freq=None)
    # First timestamps: target present, speed still NaN (ffill cannot invent past).
    early = wide[wide["time"] < t0 + timedelta(seconds=3)]
    assert not early.empty
    assert early["avg_speed_kmh"].isna().all()
    late = wide[wide["time"] >= t0 + timedelta(seconds=3)]
    assert late["avg_speed_kmh"].notna().all()
    # Ensure early was not filled with the future 43.0 value.
    assert not (early["avg_speed_kmh"] == 43.0).any()


def test_build_keeps_assets_separate() -> None:
    db = MagicMock()
    builder = RoadCongestionDatasetBuilder(db)
    rows_a = _raw_rows_for_segment("RD-A-01", n=6)
    rows_c = _raw_rows_for_segment("RD-C-01", n=6, start=_ts(1))

    def fake_load(*_a, **_k):  # type: ignore[no-untyped-def]
        return ["RD-A-01", "RD-C-01"], rows_a + rows_c

    with (
        patch("app.ml.road.dataset.load_road_segment_telemetry", side_effect=fake_load),
        patch(
            "app.ml.road.dataset.load_road_segment_context",
            side_effect=lambda _db, aid: {
                "asset_id": aid,
                "asset_name": aid,
                "zone_id": "zone-a" if aid.endswith("A-01") else "zone-c",
                "utility_kind": ROAD_UTILITY_KIND,
                "asset_type": ROAD_SEGMENT_ASSET_TYPE,
            },
        ),
    ):
        panel = builder.build(resample=False)

    assert set(panel["asset_id"]) == {"RD-A-01", "RD-C-01"}
    assert panel["utility_kind"].unique().tolist() == [ROAD_UTILITY_KIND]
    assert panel["asset_type"].unique().tolist() == [ROAD_SEGMENT_ASSET_TYPE]
    # No cross-asset timestamp collapse into one series.
    assert panel.groupby("asset_id").size().min() >= 1
    for col in FORECAST_METRIC_KEYS:
        assert col in panel.columns


def test_empty_history_returns_empty_panel_and_insufficient_readiness() -> None:
    db = MagicMock()
    builder = RoadCongestionDatasetBuilder(
        db, readiness_threshold=timedelta(hours=2)
    )

    with (
        patch(
            "app.ml.road.dataset.load_road_segment_telemetry",
            return_value=(["RD-A-01"], []),
        ),
        patch(
            "app.ml.road.dataset.resolve_road_segment_asset_ids",
            return_value=["RD-A-01"],
        ),
        patch(
            "app.ml.road.dataset.load_road_segment_context",
            return_value={
                "asset_id": "RD-A-01",
                "asset_name": "Zone A",
                "zone_id": "zone-a",
                "utility_kind": ROAD_UTILITY_KIND,
                "asset_type": ROAD_SEGMENT_ASSET_TYPE,
            },
        ),
    ):
        panel = builder.build()
        report = builder.readiness_report()

    assert list(panel.columns) == [
        "time",
        "asset_id",
        "asset_name",
        "zone_id",
        "utility_kind",
        "asset_type",
        *FORECAST_METRIC_KEYS,
    ]
    assert panel.empty
    assert len(report) == 1
    assert report[0].sufficient_history is False
    assert report[0].raw_reading_count == 0
    assert "No accepted-quality" in report[0].explanation


def test_insufficient_history_reporting_below_two_hour_threshold() -> None:
    db = MagicMock()
    builder = RoadCongestionDatasetBuilder(
        db, readiness_threshold=timedelta(hours=2)
    )
    # ~55 seconds of dense ticks — far below 2h.
    rows = _raw_rows_for_segment("RD-B-01", n=12)

    with (
        patch(
            "app.ml.road.dataset.load_road_segment_telemetry",
            return_value=(["RD-B-01"], rows),
        ),
        patch(
            "app.ml.road.dataset.resolve_road_segment_asset_ids",
            return_value=["RD-B-01"],
        ),
        patch(
            "app.ml.road.dataset.load_road_segment_context",
            return_value={
                "asset_id": "RD-B-01",
                "asset_name": "Zone B",
                "zone_id": "zone-b",
                "utility_kind": ROAD_UTILITY_KIND,
                "asset_type": ROAD_SEGMENT_ASSET_TYPE,
            },
        ),
    ):
        report = builder.readiness_report(resample=True)

    assert len(report) == 1
    r = report[0]
    assert r.asset_id == "RD-B-01"
    assert r.zone_id == "zone-b"
    assert r.first_observed_at is not None
    assert r.last_observed_at is not None
    assert r.raw_reading_count == 12 * len(FORECAST_METRIC_KEYS)
    assert r.resampled_observation_count > 0
    assert r.sampling_interval == FALLBACK_RESAMPLE_FREQ  # short span → 1s
    assert r.sufficient_history is False
    assert r.readiness_threshold_seconds == 7200.0
    assert "Insufficient history" in r.explanation


def test_sufficient_history_when_span_and_points_meet_threshold() -> None:
    db = MagicMock()
    builder = RoadCongestionDatasetBuilder(
        db, readiness_threshold=timedelta(hours=2)
    )
    # 2h+ of 1-minute congestion samples.
    start = _ts(0)
    rows = []
    for i in range(130):
        recorded = start + timedelta(minutes=i)
        rows.append(
            {
                "id": f"c-{i}",
                "sensor_id": "SNS-RD-D-01-congestion_index",
                "asset_id": "RD-D-01",
                "asset_name": "RD-D-01",
                "metric_key": "congestion_index",
                "value": 0.3 + (i % 10) * 0.01,
                "unit": "0-1",
                "quality": "good",
                "recorded_at": recorded,
            }
        )
        rows.append(
            {
                "id": f"s-{i}",
                "sensor_id": "SNS-RD-D-01-avg_speed_kmh",
                "asset_id": "RD-D-01",
                "asset_name": "RD-D-01",
                "metric_key": "avg_speed_kmh",
                "value": 42.0,
                "unit": "km/h",
                "quality": "good",
                "recorded_at": recorded,
            }
        )

    with (
        patch(
            "app.ml.road.dataset.load_road_segment_telemetry",
            return_value=(["RD-D-01"], rows),
        ),
        patch(
            "app.ml.road.dataset.resolve_road_segment_asset_ids",
            return_value=["RD-D-01"],
        ),
        patch(
            "app.ml.road.dataset.load_road_segment_context",
            return_value={
                "asset_id": "RD-D-01",
                "asset_name": "Zone D",
                "zone_id": "zone-d",
                "utility_kind": ROAD_UTILITY_KIND,
                "asset_type": ROAD_SEGMENT_ASSET_TYPE,
            },
        ),
    ):
        report = builder.readiness_report(resample=True)

    r = report[0]
    assert r.sufficient_history is True
    assert r.sampling_interval == PREFERRED_RESAMPLE_FREQ
    assert r.observed_span_seconds >= 7200.0
    assert r.resampled_observation_count >= 10
    assert "meets the POC readiness threshold" in r.explanation


def test_ineligible_asset_readiness_explanation() -> None:
    db = MagicMock()
    builder = RoadCongestionDatasetBuilder(db)
    with (
        patch(
            "app.ml.road.dataset.resolve_road_segment_asset_ids",
            return_value=[],
        ),
        patch(
            "app.ml.road.dataset.load_road_segment_telemetry",
            return_value=([], []),
        ),
    ):
        report = builder.readiness_report(asset_id="JCT-A-01")
    assert len(report) == 1
    assert report[0].sufficient_history is False
    assert "not an eligible Road road_segment" in report[0].explanation


def test_timestamps_sorted_chronologically_per_asset() -> None:
    db = MagicMock()
    builder = RoadCongestionDatasetBuilder(db)
    # Deliberately reverse-order input.
    rows = list(reversed(_raw_rows_for_segment("RD-A-01", n=8)))

    with (
        patch(
            "app.ml.road.dataset.load_road_segment_telemetry",
            return_value=(["RD-A-01"], rows),
        ),
        patch(
            "app.ml.road.dataset.load_road_segment_context",
            return_value={
                "asset_id": "RD-A-01",
                "asset_name": "A",
                "zone_id": "zone-a",
                "utility_kind": ROAD_UTILITY_KIND,
                "asset_type": ROAD_SEGMENT_ASSET_TYPE,
            },
        ),
    ):
        panel = builder.build(resample=False)

    times = list(panel["time"])
    assert times == sorted(times)


def test_water_power_gas_communications_ml_untouched_importable() -> None:
    from app.ml.forecasting.dataset import ForecastDatasetBuilder
    from app.ml.gas.forecast_dataset import GasDemandDatasetBuilder
    from app.ml.power.forecast_dataset import PowerLoadDatasetBuilder
    from app.ml.power.dataset import TransformerDatasetBuilder

    assert ForecastDatasetBuilder is not None
    assert GasDemandDatasetBuilder is not None
    assert PowerLoadDatasetBuilder is not None
    assert TransformerDatasetBuilder is not None
