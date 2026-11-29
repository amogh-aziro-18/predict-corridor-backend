"""Phase U3.13.1 — Airport terminal HVAC ML dataset foundation (no train / no HTTP)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd

from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.ml.airport.constants import (
    ACCEPTED_QUALITY_VALUES,
    AIRPORT_UTILITY_KIND,
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_FORECAST_INTERVAL,
    FALLBACK_RESAMPLE_FREQ,
    FEATURE_METRIC_KEYS,
    FORECAST_METRIC_KEYS,
    FUEL_FARM_ASSET_TYPE,
    METRIC_UNITS,
    MIN_RESAMPLED_POINTS_FOR_POC,
    MIN_SPAN_FOR_POC_READY,
    MIN_TRAINING_POINTS_PROPHET,
    PDM_METRIC_KEYS,
    PREFERRED_RESAMPLE_FREQ,
    PROPHET_AIRPORT_HVAC_LOAD_ARTIFACT_TEMPLATE,
    TARGET_METRIC_KEY,
    TERMINAL_HVAC_ASSET_TYPE,
    XGBOOST_AIRPORT_FUEL_FARM_PDM_ARTIFACT_NAME,
)
from app.ml.airport.dataset import AirportHvacDatasetBuilder, metric_units
from app.ml.airport.loader import (
    load_terminal_hvac_telemetry,
    resolve_fuel_farm_asset_ids,
    resolve_terminal_hvac_asset_ids,
)
from app.utilities.airport.seed_catalog import AIRPORT_ASSET_IDS


def _ts(minute: int, second: int = 0) -> datetime:
    return datetime(2026, 11, 3, 12, minute, second, tzinfo=timezone.utc)


def _raw_rows_for_trm(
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
                value = 45.0 + i * 0.5
            elif metric == "space_temp_c":
                value = 24.0 + i * 0.05
            else:
                value = 12.0 + i * 0.1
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


def test_forecast_metric_keys_gates_horizon_and_artifact_names() -> None:
    assert TARGET_METRIC_KEY == "hvac_load_pct"
    assert FORECAST_METRIC_KEYS == (
        "hvac_load_pct",
        "space_temp_c",
        "power_draw_kw",
    )
    assert FEATURE_METRIC_KEYS == ("space_temp_c", "power_draw_kw")
    assert "lighting_ok" not in FORECAST_METRIC_KEYS
    assert "fuel_system_ok" not in FORECAST_METRIC_KEYS
    assert "pump_online" not in FORECAST_METRIC_KEYS
    assert "aqi" not in FORECAST_METRIC_KEYS
    assert metric_units() == METRIC_UNITS
    assert METRIC_UNITS["hvac_load_pct"] == "%"
    assert METRIC_UNITS["space_temp_c"] == "°C"
    assert METRIC_UNITS["power_draw_kw"] == "kW"
    assert ACCEPTED_QUALITY_VALUES == frozenset({"good"})
    assert MIN_SPAN_FOR_POC_READY == timedelta(hours=2)
    assert MIN_RESAMPLED_POINTS_FOR_POC == 10
    assert PREFERRED_RESAMPLE_FREQ == "1min"
    assert FALLBACK_RESAMPLE_FREQ == "1s"
    assert DEFAULT_FORECAST_HORIZON == timedelta(hours=1)
    assert DEFAULT_FORECAST_INTERVAL == "1min"
    assert MIN_TRAINING_POINTS_PROPHET == 10
    assert (
        PROPHET_AIRPORT_HVAC_LOAD_ARTIFACT_TEMPLATE
        == "prophet_airport_hvac_load_{asset_id}.pkl"
    )
    assert (
        XGBOOST_AIRPORT_FUEL_FARM_PDM_ARTIFACT_NAME
        == "xgboost_airport_fuel_farm_pdm.pkl"
    )
    assert TERMINAL_HVAC_ASSET_TYPE == "terminal_hvac"
    assert FUEL_FARM_ASSET_TYPE == "fuel_farm"
    assert PDM_METRIC_KEYS == (
        "power_draw_kw",
        "fuel_level_pct",
        "fuel_system_ok",
    )


# ---------------------------------------------------------------------------
# Loader: Airport TRM-* only — RWY/FUEL/APR + peer utilities excluded
# ---------------------------------------------------------------------------


def test_resolve_terminal_hvac_returns_trm_excludes_rwy_fuel_apr() -> None:
    from app.domain.models import Asset

    seed_all()
    db = SessionLocal()
    try:
        ids = resolve_terminal_hvac_asset_ids(db)
        expected = {"TRM-A-01", "TRM-B-01", "TRM-C-01", "TRM-D-01"}
        assert set(ids) == expected
        assert all(aid.startswith("TRM-") for aid in ids)
        assert set(ids).issubset(set(AIRPORT_ASSET_IDS))
        assert "RWY-A-01" not in ids
        assert "FUEL-A-01" not in ids
        assert "APR-A-01" not in ids

        zones = {a.zone_id for a in db.query(Asset).filter(Asset.id.in_(ids)).all()}
        assert zones == {"zone-a", "zone-b", "zone-c", "zone-d"}

        assert resolve_terminal_hvac_asset_ids(db, asset_id="RWY-A-01") == []
        assert resolve_terminal_hvac_asset_ids(db, asset_id="FUEL-C-01") == []
        assert resolve_terminal_hvac_asset_ids(db, asset_id="APR-D-01") == []
        assert resolve_terminal_hvac_asset_ids(db, asset_id="HVAC-A-01") == []
        assert resolve_terminal_hvac_asset_ids(db, asset_id="RD-A-01") == []
        assert resolve_terminal_hvac_asset_ids(db, zone_id="zone-c") == ["TRM-C-01"]

        fuel_ids = resolve_fuel_farm_asset_ids(db)
        assert set(fuel_ids) == {
            "FUEL-A-01",
            "FUEL-B-01",
            "FUEL-C-01",
            "FUEL-D-01",
        }
        assert resolve_fuel_farm_asset_ids(db, asset_id="TRM-A-01") == []
        assert resolve_fuel_farm_asset_ids(db, asset_id="HVAC-A-01") == []
    finally:
        db.close()


def test_loader_passes_airport_utility_and_forecast_metrics_only() -> None:
    seed_all()
    db = SessionLocal()
    try:
        captured: list[dict] = []

        def fake_history_rows(self, **kwargs):  # type: ignore[no-untyped-def]
            captured.append(kwargs)
            return []

        with patch(
            "app.ml.airport.loader.TelemetryRepository.history_rows",
            new=fake_history_rows,
        ):
            asset_ids, rows = load_terminal_hvac_telemetry(db)
        assert set(asset_ids) == {
            "TRM-A-01",
            "TRM-B-01",
            "TRM-C-01",
            "TRM-D-01",
        }
        assert rows == []
        assert len(captured) == 4
        for kwargs in captured:
            assert kwargs["utility_kind"] == AIRPORT_UTILITY_KIND
            assert set(kwargs["metric_keys"]) == set(FORECAST_METRIC_KEYS)
            assert "lighting_ok" not in kwargs["metric_keys"]
            assert "fuel_system_ok" not in kwargs["metric_keys"]
            assert "pump_online" not in kwargs["metric_keys"]
            assert kwargs["asset_id"].startswith("TRM-")
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Dataset preparation (synthetic — no DB writes)
# ---------------------------------------------------------------------------


def test_prepare_raw_frame_filters_poor_quality_and_normalizes_utc() -> None:
    db = MagicMock()
    builder = AirportHvacDatasetBuilder(db)
    naive = datetime(2026, 11, 3, 12, 0, 0)
    rows = [
        {
            "asset_id": "TRM-A-01",
            "metric_key": "hvac_load_pct",
            "value": 48.0,
            "unit": "%",
            "quality": "good",
            "recorded_at": naive,
        },
        {
            "asset_id": "TRM-A-01",
            "metric_key": "hvac_load_pct",
            "value": 90.0,
            "unit": "%",
            "quality": "bad",
            "recorded_at": naive + timedelta(seconds=5),
        },
        {
            "asset_id": "TRM-A-01",
            "metric_key": "hvac_load_pct",
            "value": 55.0,
            "unit": "%",
            "quality": "uncertain",
            "recorded_at": naive + timedelta(seconds=10),
        },
    ]
    frame = builder._prepare_raw_frame(rows)
    assert len(frame) == 1
    assert float(frame.iloc[0]["value"]) == 48.0
    assert frame.iloc[0]["recorded_at"].tzinfo is not None


def test_duplicate_timestamps_are_averaged_not_invented() -> None:
    db = MagicMock()
    builder = AirportHvacDatasetBuilder(db)
    ts = _ts(0)
    group = pd.DataFrame(
        {
            "recorded_at": [ts, ts, ts + timedelta(seconds=5)],
            "metric_key": ["hvac_load_pct"] * 3,
            "value": [40.0, 50.0, 60.0],
            "asset_id": ["TRM-A-01"] * 3,
            "quality": ["good"] * 3,
        }
    )
    group["recorded_at"] = pd.to_datetime(group["recorded_at"], utc=True)
    wide = builder._pivot_asset(group, resample=False, freq=None)
    assert len(wide) == 2
    first = wide.iloc[0]
    assert abs(float(first["hvac_load_pct"]) - 45.0) < 1e-9


def test_no_future_feature_backfill() -> None:
    """Feature values must not leak from the future into earlier timestamps."""
    db = MagicMock()
    builder = AirportHvacDatasetBuilder(db)
    t0 = _ts(0)
    rows = []
    for i in range(5):
        rows.append(
            {
                "recorded_at": t0 + timedelta(seconds=i),
                "metric_key": "hvac_load_pct",
                "value": 40.0 + i,
            }
        )
    # space_temp appears only from t=3 onward.
    for i in range(3, 5):
        rows.append(
            {
                "recorded_at": t0 + timedelta(seconds=i),
                "metric_key": "space_temp_c",
                "value": 25.0 + i,
            }
        )
    group = pd.DataFrame(rows)
    group["recorded_at"] = pd.to_datetime(group["recorded_at"], utc=True)
    wide = builder._pivot_asset(group, resample=False, freq=None)
    early = wide[wide["time"] < t0 + timedelta(seconds=3)]
    assert not early.empty
    assert early["space_temp_c"].isna().all()
    late = wide[wide["time"] >= t0 + timedelta(seconds=3)]
    assert late["space_temp_c"].notna().all()
    assert not (early["space_temp_c"] == 28.0).any()


def test_build_keeps_assets_separate_trm_only() -> None:
    db = MagicMock()
    builder = AirportHvacDatasetBuilder(db)
    rows_a = _raw_rows_for_trm("TRM-A-01", n=6)
    rows_c = _raw_rows_for_trm("TRM-C-01", n=6, start=_ts(1))

    def fake_load(*_a, **_k):  # type: ignore[no-untyped-def]
        return ["TRM-A-01", "TRM-C-01"], rows_a + rows_c

    with (
        patch("app.ml.airport.dataset.load_terminal_hvac_telemetry", side_effect=fake_load),
        patch(
            "app.ml.airport.dataset.load_terminal_hvac_context",
            side_effect=lambda _db, aid: {
                "asset_id": aid,
                "asset_name": aid,
                "zone_id": "zone-a" if aid.endswith("A-01") else "zone-c",
                "utility_kind": AIRPORT_UTILITY_KIND,
                "asset_type": TERMINAL_HVAC_ASSET_TYPE,
            },
        ),
    ):
        panel = builder.build(resample=False)

    assert set(panel["asset_id"]) == {"TRM-A-01", "TRM-C-01"}
    assert panel["utility_kind"].unique().tolist() == [AIRPORT_UTILITY_KIND]
    assert panel["asset_type"].unique().tolist() == [TERMINAL_HVAC_ASSET_TYPE]
    assert "RWY-A-01" not in set(panel["asset_id"])
    assert "FUEL-A-01" not in set(panel["asset_id"])
    assert panel.groupby("asset_id").size().min() >= 1
    for col in FORECAST_METRIC_KEYS:
        assert col in panel.columns


def test_empty_history_returns_empty_panel_and_insufficient_readiness() -> None:
    db = MagicMock()
    builder = AirportHvacDatasetBuilder(
        db, readiness_threshold=timedelta(hours=2)
    )

    with (
        patch(
            "app.ml.airport.dataset.load_terminal_hvac_telemetry",
            return_value=(["TRM-A-01"], []),
        ),
        patch(
            "app.ml.airport.dataset.resolve_terminal_hvac_asset_ids",
            return_value=["TRM-A-01"],
        ),
        patch(
            "app.ml.airport.dataset.load_terminal_hvac_context",
            return_value={
                "asset_id": "TRM-A-01",
                "asset_name": "Zone A Terminal HVAC",
                "zone_id": "zone-a",
                "utility_kind": AIRPORT_UTILITY_KIND,
                "asset_type": TERMINAL_HVAC_ASSET_TYPE,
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
    builder = AirportHvacDatasetBuilder(
        db, readiness_threshold=timedelta(hours=2)
    )
    # ~55 seconds of dense ticks — far below 2h.
    rows = _raw_rows_for_trm("TRM-B-01", n=12)

    with (
        patch(
            "app.ml.airport.dataset.load_terminal_hvac_telemetry",
            return_value=(["TRM-B-01"], rows),
        ),
        patch(
            "app.ml.airport.dataset.resolve_terminal_hvac_asset_ids",
            return_value=["TRM-B-01"],
        ),
        patch(
            "app.ml.airport.dataset.load_terminal_hvac_context",
            return_value={
                "asset_id": "TRM-B-01",
                "asset_name": "Zone B Terminal HVAC",
                "zone_id": "zone-b",
                "utility_kind": AIRPORT_UTILITY_KIND,
                "asset_type": TERMINAL_HVAC_ASSET_TYPE,
            },
        ),
    ):
        report = builder.readiness_report(resample=True)

    assert len(report) == 1
    r = report[0]
    assert r.asset_id == "TRM-B-01"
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
    builder = AirportHvacDatasetBuilder(
        db, readiness_threshold=timedelta(hours=2)
    )
    # 2h+ of 1-minute HVAC load samples (synthetic — no wall-clock wait).
    start = _ts(0)
    rows = []
    for i in range(130):
        recorded = start + timedelta(minutes=i)
        rows.append(
            {
                "id": f"h-{i}",
                "sensor_id": "SNS-TRM-D-01-hvac_load_pct",
                "asset_id": "TRM-D-01",
                "asset_name": "TRM-D-01",
                "metric_key": "hvac_load_pct",
                "value": 50.0 + (i % 10) * 0.5,
                "unit": "%",
                "quality": "good",
                "recorded_at": recorded,
            }
        )
        rows.append(
            {
                "id": f"t-{i}",
                "sensor_id": "SNS-TRM-D-01-space_temp_c",
                "asset_id": "TRM-D-01",
                "asset_name": "TRM-D-01",
                "metric_key": "space_temp_c",
                "value": 26.0,
                "unit": "°C",
                "quality": "good",
                "recorded_at": recorded,
            }
        )

    with (
        patch(
            "app.ml.airport.dataset.load_terminal_hvac_telemetry",
            return_value=(["TRM-D-01"], rows),
        ),
        patch(
            "app.ml.airport.dataset.resolve_terminal_hvac_asset_ids",
            return_value=["TRM-D-01"],
        ),
        patch(
            "app.ml.airport.dataset.load_terminal_hvac_context",
            return_value={
                "asset_id": "TRM-D-01",
                "asset_name": "Zone D Terminal HVAC",
                "zone_id": "zone-d",
                "utility_kind": AIRPORT_UTILITY_KIND,
                "asset_type": TERMINAL_HVAC_ASSET_TYPE,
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
    builder = AirportHvacDatasetBuilder(db)
    with (
        patch(
            "app.ml.airport.dataset.resolve_terminal_hvac_asset_ids",
            return_value=[],
        ),
        patch(
            "app.ml.airport.dataset.load_terminal_hvac_telemetry",
            return_value=([], []),
        ),
    ):
        report = builder.readiness_report(asset_id="RWY-A-01")
    assert len(report) == 1
    assert report[0].sufficient_history is False
    assert "not an eligible Airport terminal_hvac" in report[0].explanation


def test_timestamps_sorted_chronologically_per_asset() -> None:
    db = MagicMock()
    builder = AirportHvacDatasetBuilder(db)
    rows = list(reversed(_raw_rows_for_trm("TRM-A-01", n=8)))

    with (
        patch(
            "app.ml.airport.dataset.load_terminal_hvac_telemetry",
            return_value=(["TRM-A-01"], rows),
        ),
        patch(
            "app.ml.airport.dataset.load_terminal_hvac_context",
            return_value={
                "asset_id": "TRM-A-01",
                "asset_name": "A",
                "zone_id": "zone-a",
                "utility_kind": AIRPORT_UTILITY_KIND,
                "asset_type": TERMINAL_HVAC_ASSET_TYPE,
            },
        ),
    ):
        panel = builder.build(resample=False)

    times = list(panel["time"])
    assert times == sorted(times)


def test_peer_ml_packages_untouched_importable() -> None:
    from app.ml.buildings.dataset import BuildingsHvacDatasetBuilder
    from app.ml.forecasting.dataset import ForecastDatasetBuilder
    from app.ml.gas.forecast_dataset import GasDemandDatasetBuilder
    from app.ml.power.forecast_dataset import PowerLoadDatasetBuilder
    from app.ml.renewables.dataset import RenewablesGenerationDatasetBuilder
    from app.ml.road.dataset import RoadCongestionDatasetBuilder

    assert BuildingsHvacDatasetBuilder is not None
    assert ForecastDatasetBuilder is not None
    assert GasDemandDatasetBuilder is not None
    assert PowerLoadDatasetBuilder is not None
    assert RenewablesGenerationDatasetBuilder is not None
    assert RoadCongestionDatasetBuilder is not None
