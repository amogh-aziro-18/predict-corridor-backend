"""Phase U2.13.1 — Renewables generation ML dataset foundation (no train / no HTTP)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd

from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.ml.renewables.constants import (
    ACCEPTED_QUALITY_VALUES,
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_FORECAST_INTERVAL,
    FALLBACK_RESAMPLE_FREQ,
    FEATURE_METRIC_KEYS,
    FORECAST_METRIC_KEYS,
    GENERATION_ASSET_TYPES,
    INVERTER_STATION_ASSET_TYPE,
    METRIC_UNITS,
    MIN_RESAMPLED_POINTS_FOR_POC,
    MIN_SPAN_FOR_POC_READY,
    MIN_TRAINING_POINTS_PROPHET,
    PREFERRED_RESAMPLE_FREQ,
    PROPHET_RENEWABLES_ACTIVE_POWER_ARTIFACT_TEMPLATE,
    RENEWABLES_UTILITY_KIND,
    SOLAR_ARRAY_ASSET_TYPE,
    TARGET_METRIC_KEY,
    WIND_TURBINE_ASSET_TYPE,
    XGBOOST_RENEWABLES_INVERTER_PDM_ARTIFACT_NAME,
)
from app.ml.renewables.dataset import RenewablesGenerationDatasetBuilder, metric_units
from app.ml.renewables.loader import (
    load_generation_telemetry,
    resolve_generation_asset_ids,
)
from app.utilities.renewables.seed_catalog import RENEWABLES_ASSET_IDS


def _ts(minute: int, second: int = 0) -> datetime:
    return datetime(2026, 11, 3, 12, minute, second, tzinfo=timezone.utc)


def _raw_rows_for_generation(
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
                value = 120.0 + i * 0.5
            elif metric == "solar_irradiance_wm2":
                value = 600.0 + i * 1.0
            elif metric == "wind_speed_ms":
                value = 8.0 + i * 0.05
            else:
                value = 40.0 + i * 0.1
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
    assert TARGET_METRIC_KEY == "active_power_kw"
    assert FORECAST_METRIC_KEYS == (
        "active_power_kw",
        "solar_irradiance_wm2",
        "wind_speed_ms",
        "energy_today_kwh",
    )
    assert FEATURE_METRIC_KEYS == (
        "solar_irradiance_wm2",
        "wind_speed_ms",
        "energy_today_kwh",
    )
    assert "aqi" not in FORECAST_METRIC_KEYS
    assert "inverter_online" not in FORECAST_METRIC_KEYS
    assert metric_units() == METRIC_UNITS
    assert METRIC_UNITS["active_power_kw"] == "kW"
    assert METRIC_UNITS["solar_irradiance_wm2"] == "W/m²"
    assert METRIC_UNITS["wind_speed_ms"] == "m/s"
    assert METRIC_UNITS["energy_today_kwh"] == "kWh"
    assert ACCEPTED_QUALITY_VALUES == frozenset({"good"})
    assert MIN_SPAN_FOR_POC_READY == timedelta(hours=2)
    assert MIN_RESAMPLED_POINTS_FOR_POC == 10
    assert PREFERRED_RESAMPLE_FREQ == "1min"
    assert FALLBACK_RESAMPLE_FREQ == "1s"
    assert DEFAULT_FORECAST_HORIZON == timedelta(hours=1)
    assert DEFAULT_FORECAST_INTERVAL == "1min"
    assert MIN_TRAINING_POINTS_PROPHET == 10
    assert (
        PROPHET_RENEWABLES_ACTIVE_POWER_ARTIFACT_TEMPLATE
        == "prophet_renewables_active_power_{asset_id}.pkl"
    )
    assert (
        XGBOOST_RENEWABLES_INVERTER_PDM_ARTIFACT_NAME
        == "xgboost_renewables_inverter_pdm.pkl"
    )
    assert GENERATION_ASSET_TYPES == frozenset(
        {SOLAR_ARRAY_ASSET_TYPE, WIND_TURBINE_ASSET_TYPE}
    )
    assert INVERTER_STATION_ASSET_TYPE == "inverter_station"
    assert INVERTER_STATION_ASSET_TYPE not in GENERATION_ASSET_TYPES


# ---------------------------------------------------------------------------
# Loader: Renewables SOL/WT only — INV excluded
# ---------------------------------------------------------------------------


def test_resolve_generation_returns_sol_wt_excludes_inv() -> None:
    from app.domain.models import Asset

    seed_all()
    db = SessionLocal()
    try:
        ids = resolve_generation_asset_ids(db)
        expected = {
            "SOL-A-01",
            "SOL-B-01",
            "SOL-C-01",
            "SOL-D-01",
            "WT-A-01",
            "WT-B-01",
            "WT-C-01",
            "WT-D-01",
        }
        assert set(ids) == expected
        assert all(not aid.startswith("INV-") for aid in ids)
        assert set(ids).issubset(set(RENEWABLES_ASSET_IDS))

        zones = {a.zone_id for a in db.query(Asset).filter(Asset.id.in_(ids)).all()}
        assert zones == {"zone-a", "zone-b", "zone-c", "zone-d"}

        assert resolve_generation_asset_ids(db, asset_id="INV-A-01") == []
        assert resolve_generation_asset_ids(db, asset_id="HVAC-A-01") == []
        assert resolve_generation_asset_ids(db, asset_id="RD-A-01") == []
        assert resolve_generation_asset_ids(db, zone_id="zone-c") == [
            "SOL-C-01",
            "WT-C-01",
        ]
        assert resolve_generation_asset_ids(
            db, asset_type=SOLAR_ARRAY_ASSET_TYPE
        ) == ["SOL-A-01", "SOL-B-01", "SOL-C-01", "SOL-D-01"]
        assert resolve_generation_asset_ids(
            db, asset_type=WIND_TURBINE_ASSET_TYPE, zone_id="zone-b"
        ) == ["WT-B-01"]
        assert resolve_generation_asset_ids(
            db, asset_type=INVERTER_STATION_ASSET_TYPE
        ) == []
    finally:
        db.close()


def test_loader_passes_renewables_utility_and_forecast_metrics_only() -> None:
    seed_all()
    db = SessionLocal()
    try:
        captured: list[dict] = []

        def fake_history_rows(self, **kwargs):  # type: ignore[no-untyped-def]
            captured.append(kwargs)
            return []

        with patch(
            "app.ml.renewables.loader.TelemetryRepository.history_rows",
            new=fake_history_rows,
        ):
            asset_ids, rows = load_generation_telemetry(db)
        assert set(asset_ids) == {
            "SOL-A-01",
            "SOL-B-01",
            "SOL-C-01",
            "SOL-D-01",
            "WT-A-01",
            "WT-B-01",
            "WT-C-01",
            "WT-D-01",
        }
        assert rows == []
        assert len(captured) == 8
        for kwargs in captured:
            assert kwargs["utility_kind"] == RENEWABLES_UTILITY_KIND
            assert set(kwargs["metric_keys"]) == set(FORECAST_METRIC_KEYS)
            assert "aqi" not in kwargs["metric_keys"]
            assert "inverter_online" not in kwargs["metric_keys"]
            assert kwargs["asset_id"].startswith(("SOL-", "WT-"))
            assert not kwargs["asset_id"].startswith("INV-")
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Dataset preparation (synthetic — no DB writes)
# ---------------------------------------------------------------------------


def test_prepare_raw_frame_filters_poor_quality_and_normalizes_utc() -> None:
    db = MagicMock()
    builder = RenewablesGenerationDatasetBuilder(db)
    naive = datetime(2026, 11, 3, 12, 0, 0)
    rows = [
        {
            "asset_id": "SOL-A-01",
            "metric_key": "active_power_kw",
            "value": 110.0,
            "unit": "kW",
            "quality": "good",
            "recorded_at": naive,
        },
        {
            "asset_id": "SOL-A-01",
            "metric_key": "active_power_kw",
            "value": 999.0,
            "unit": "kW",
            "quality": "bad",
            "recorded_at": naive + timedelta(seconds=5),
        },
        {
            "asset_id": "SOL-A-01",
            "metric_key": "active_power_kw",
            "value": 55.0,
            "unit": "kW",
            "quality": "uncertain",
            "recorded_at": naive + timedelta(seconds=10),
        },
        {
            "asset_id": "SOL-A-01",
            "metric_key": "active_power_kw",
            "value": 80.0,
            "unit": "kW",
            "quality": "unknown",
            "recorded_at": naive + timedelta(seconds=15),
        },
    ]
    frame = builder._prepare_raw_frame(rows)
    assert len(frame) == 1
    assert float(frame.iloc[0]["value"]) == 110.0
    assert frame.iloc[0]["recorded_at"].tzinfo is not None


def test_duplicate_timestamps_are_averaged_not_invented() -> None:
    db = MagicMock()
    builder = RenewablesGenerationDatasetBuilder(db)
    ts = _ts(0)
    group = pd.DataFrame(
        {
            "recorded_at": [ts, ts, ts + timedelta(seconds=5)],
            "metric_key": ["active_power_kw"] * 3,
            "value": [100.0, 120.0, 140.0],
            "asset_id": ["SOL-A-01"] * 3,
            "quality": ["good"] * 3,
        }
    )
    group["recorded_at"] = pd.to_datetime(group["recorded_at"], utc=True)
    wide = builder._pivot_asset(group, resample=False, freq=None)
    assert len(wide) == 2
    first = wide.iloc[0]
    assert abs(float(first["active_power_kw"]) - 110.0) < 1e-9


def test_no_future_feature_backfill() -> None:
    """Feature values must not leak from the future into earlier timestamps."""
    db = MagicMock()
    builder = RenewablesGenerationDatasetBuilder(db)
    t0 = _ts(0)
    rows = []
    for i in range(5):
        rows.append(
            {
                "recorded_at": t0 + timedelta(seconds=i),
                "metric_key": "active_power_kw",
                "value": 100.0 + i,
            }
        )
    # solar_irradiance appears only from t=3 onward.
    for i in range(3, 5):
        rows.append(
            {
                "recorded_at": t0 + timedelta(seconds=i),
                "metric_key": "solar_irradiance_wm2",
                "value": 700.0 + i,
            }
        )
    group = pd.DataFrame(rows)
    group["recorded_at"] = pd.to_datetime(group["recorded_at"], utc=True)
    wide = builder._pivot_asset(group, resample=False, freq=None)
    early = wide[wide["time"] < t0 + timedelta(seconds=3)]
    assert not early.empty
    assert early["solar_irradiance_wm2"].isna().all()
    late = wide[wide["time"] >= t0 + timedelta(seconds=3)]
    assert late["solar_irradiance_wm2"].notna().all()
    assert not (early["solar_irradiance_wm2"] == 703.0).any()


def test_build_keeps_assets_separate_sol_and_wt() -> None:
    db = MagicMock()
    builder = RenewablesGenerationDatasetBuilder(db)
    rows_sol = _raw_rows_for_generation("SOL-A-01", n=6)
    rows_wt = _raw_rows_for_generation("WT-C-01", n=6, start=_ts(1))

    def fake_load(*_a, **_k):  # type: ignore[no-untyped-def]
        return ["SOL-A-01", "WT-C-01"], rows_sol + rows_wt

    with (
        patch(
            "app.ml.renewables.dataset.load_generation_telemetry",
            side_effect=fake_load,
        ),
        patch(
            "app.ml.renewables.dataset.load_generation_asset_context",
            side_effect=lambda _db, aid: {
                "asset_id": aid,
                "asset_name": aid,
                "zone_id": "zone-a" if aid.startswith("SOL-") else "zone-c",
                "utility_kind": RENEWABLES_UTILITY_KIND,
                "asset_type": (
                    SOLAR_ARRAY_ASSET_TYPE
                    if aid.startswith("SOL-")
                    else WIND_TURBINE_ASSET_TYPE
                ),
            },
        ),
    ):
        panel = builder.build(resample=False)

    assert set(panel["asset_id"]) == {"SOL-A-01", "WT-C-01"}
    assert panel["utility_kind"].unique().tolist() == [RENEWABLES_UTILITY_KIND]
    assert set(panel["asset_type"]) == {
        SOLAR_ARRAY_ASSET_TYPE,
        WIND_TURBINE_ASSET_TYPE,
    }
    assert "INV-A-01" not in set(panel["asset_id"])
    assert panel.groupby("asset_id").size().min() >= 1
    for col in FORECAST_METRIC_KEYS:
        assert col in panel.columns


def test_empty_history_returns_empty_panel_and_insufficient_readiness() -> None:
    db = MagicMock()
    builder = RenewablesGenerationDatasetBuilder(
        db, readiness_threshold=timedelta(hours=2)
    )

    with (
        patch(
            "app.ml.renewables.dataset.load_generation_telemetry",
            return_value=(["SOL-A-01"], []),
        ),
        patch(
            "app.ml.renewables.dataset.resolve_generation_asset_ids",
            return_value=["SOL-A-01"],
        ),
        patch(
            "app.ml.renewables.dataset.load_generation_asset_context",
            return_value={
                "asset_id": "SOL-A-01",
                "asset_name": "Zone A Solar",
                "zone_id": "zone-a",
                "utility_kind": RENEWABLES_UTILITY_KIND,
                "asset_type": SOLAR_ARRAY_ASSET_TYPE,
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
    builder = RenewablesGenerationDatasetBuilder(
        db, readiness_threshold=timedelta(hours=2)
    )
    # ~55 seconds of dense ticks — far below 2h.
    rows = _raw_rows_for_generation("WT-B-01", n=12)

    with (
        patch(
            "app.ml.renewables.dataset.load_generation_telemetry",
            return_value=(["WT-B-01"], rows),
        ),
        patch(
            "app.ml.renewables.dataset.resolve_generation_asset_ids",
            return_value=["WT-B-01"],
        ),
        patch(
            "app.ml.renewables.dataset.load_generation_asset_context",
            return_value={
                "asset_id": "WT-B-01",
                "asset_name": "Zone B Wind",
                "zone_id": "zone-b",
                "utility_kind": RENEWABLES_UTILITY_KIND,
                "asset_type": WIND_TURBINE_ASSET_TYPE,
            },
        ),
    ):
        report = builder.readiness_report(resample=True)

    assert len(report) == 1
    r = report[0]
    assert r.asset_id == "WT-B-01"
    assert r.zone_id == "zone-b"
    assert r.asset_type == WIND_TURBINE_ASSET_TYPE
    assert r.first_observed_at is not None
    assert r.last_observed_at is not None
    assert r.raw_reading_count == 12 * len(FORECAST_METRIC_KEYS)
    assert r.resampled_observation_count > 0
    assert r.sampling_interval == FALLBACK_RESAMPLE_FREQ  # short span → 1s
    assert r.sufficient_history is False
    assert r.readiness_threshold_seconds == 7200.0
    assert "Insufficient history" in r.explanation
    payload = r.to_dict()
    assert payload["sufficient_history"] is False
    assert isinstance(payload["first_observed_at"], str)


def test_sufficient_history_when_span_and_points_meet_threshold() -> None:
    db = MagicMock()
    builder = RenewablesGenerationDatasetBuilder(
        db, readiness_threshold=timedelta(hours=2)
    )
    # 2h+ of 1-minute active_power samples (synthetic — no wall-clock wait).
    start = _ts(0)
    rows = []
    for i in range(130):
        recorded = start + timedelta(minutes=i)
        rows.append(
            {
                "id": f"p-{i}",
                "sensor_id": "SNS-SOL-D-01-active_power_kw",
                "asset_id": "SOL-D-01",
                "asset_name": "SOL-D-01",
                "metric_key": "active_power_kw",
                "value": 150.0 + (i % 10) * 0.5,
                "unit": "kW",
                "quality": "good",
                "recorded_at": recorded,
            }
        )
        rows.append(
            {
                "id": f"s-{i}",
                "sensor_id": "SNS-SOL-D-01-solar_irradiance_wm2",
                "asset_id": "SOL-D-01",
                "asset_name": "SOL-D-01",
                "metric_key": "solar_irradiance_wm2",
                "value": 650.0,
                "unit": "W/m²",
                "quality": "good",
                "recorded_at": recorded,
            }
        )

    with (
        patch(
            "app.ml.renewables.dataset.load_generation_telemetry",
            return_value=(["SOL-D-01"], rows),
        ),
        patch(
            "app.ml.renewables.dataset.resolve_generation_asset_ids",
            return_value=["SOL-D-01"],
        ),
        patch(
            "app.ml.renewables.dataset.load_generation_asset_context",
            return_value={
                "asset_id": "SOL-D-01",
                "asset_name": "Zone D Solar",
                "zone_id": "zone-d",
                "utility_kind": RENEWABLES_UTILITY_KIND,
                "asset_type": SOLAR_ARRAY_ASSET_TYPE,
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


def test_ineligible_inv_asset_readiness_explanation() -> None:
    db = MagicMock()
    builder = RenewablesGenerationDatasetBuilder(db)
    with (
        patch(
            "app.ml.renewables.dataset.resolve_generation_asset_ids",
            return_value=[],
        ),
        patch(
            "app.ml.renewables.dataset.load_generation_telemetry",
            return_value=([], []),
        ),
    ):
        report = builder.readiness_report(asset_id="INV-A-01")
    assert len(report) == 1
    assert report[0].sufficient_history is False
    assert "not an eligible Renewables generation" in report[0].explanation


def test_timestamps_sorted_chronologically_per_asset() -> None:
    db = MagicMock()
    builder = RenewablesGenerationDatasetBuilder(db)
    rows = list(reversed(_raw_rows_for_generation("SOL-A-01", n=8)))

    with (
        patch(
            "app.ml.renewables.dataset.load_generation_telemetry",
            return_value=(["SOL-A-01"], rows),
        ),
        patch(
            "app.ml.renewables.dataset.load_generation_asset_context",
            return_value={
                "asset_id": "SOL-A-01",
                "asset_name": "A",
                "zone_id": "zone-a",
                "utility_kind": RENEWABLES_UTILITY_KIND,
                "asset_type": SOLAR_ARRAY_ASSET_TYPE,
            },
        ),
    ):
        panel = builder.build(resample=False)

    times = list(panel["time"])
    assert times == sorted(times)


def test_u2131_dataset_surface_still_present() -> None:
    """U2.13.1 dataset builders remain alongside later forecast/PdM modules."""
    import importlib
    import pkgutil

    import app.ml.renewables as pkg

    module_names = {m.name for m in pkgutil.iter_modules(pkg.__path__)}
    assert "constants" in module_names
    assert "loader" in module_names
    assert "dataset" in module_names
    imported = importlib.import_module("app.ml.renewables")
    assert hasattr(imported, "RenewablesGenerationDatasetBuilder")
    assert hasattr(imported, "resolve_generation_asset_ids")



def test_peer_ml_packages_untouched_importable() -> None:
    from app.ml.buildings.dataset import BuildingsHvacDatasetBuilder
    from app.ml.forecasting.dataset import ForecastDatasetBuilder
    from app.ml.gas.forecast_dataset import GasDemandDatasetBuilder
    from app.ml.power.dataset import TransformerDatasetBuilder
    from app.ml.power.forecast_dataset import PowerLoadDatasetBuilder
    from app.ml.road.dataset import RoadCongestionDatasetBuilder

    assert BuildingsHvacDatasetBuilder is not None
    assert ForecastDatasetBuilder is not None
    assert GasDemandDatasetBuilder is not None
    assert PowerLoadDatasetBuilder is not None
    assert TransformerDatasetBuilder is not None
    assert RoadCongestionDatasetBuilder is not None
