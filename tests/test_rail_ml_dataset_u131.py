"""Phase U4.13.1 — Rail traction-load ML dataset foundation (no train / no HTTP)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd

from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.ml.rail.constants import (
    ACCEPTED_QUALITY_VALUES,
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_FORECAST_INTERVAL,
    FALLBACK_RESAMPLE_FREQ,
    FEATURE_METRIC_KEYS,
    FORECAST_METRIC_KEYS,
    METRIC_UNITS,
    MIN_RESAMPLED_POINTS_FOR_POC,
    MIN_SPAN_FOR_POC_READY,
    MIN_TRAINING_POINTS_PROPHET,
    PDM_METRIC_KEYS,
    PREFERRED_RESAMPLE_FREQ,
    PROPHET_RAIL_TRACTION_LOAD_ARTIFACT_TEMPLATE,
    RAIL_UTILITY_KIND,
    SIGNALLING_CABIN_ASSET_TYPE,
    TARGET_METRIC_KEY,
    TRACTION_SUBSTATION_ASSET_TYPE,
    XGBOOST_RAIL_SIGNALLING_PDM_ARTIFACT_NAME,
)
from app.ml.rail.dataset import RailTractionDatasetBuilder, metric_units
from app.ml.rail.loader import (
    load_traction_telemetry,
    resolve_signalling_cabin_asset_ids,
    resolve_traction_substation_asset_ids,
)
from app.utilities.rail.seed_catalog import RAIL_ASSET_IDS


def _ts(minute: int, second: int = 0) -> datetime:
    return datetime(2026, 11, 3, 12, minute, second, tzinfo=timezone.utc)


def _raw_rows_for_trac(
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
            elif metric == "voltage_kv":
                value = 25.0 + i * 0.01
            else:
                value = 80.0 + i * 0.1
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
    assert TARGET_METRIC_KEY == "traction_load_pct"
    assert FORECAST_METRIC_KEYS == (
        "traction_load_pct",
        "power_draw_kw",
        "voltage_kv",
    )
    assert FEATURE_METRIC_KEYS == ("power_draw_kw", "voltage_kv")
    assert "signal_ok" not in FORECAST_METRIC_KEYS
    assert "interlocking_ok" not in FORECAST_METRIC_KEYS
    assert "substation_online" not in FORECAST_METRIC_KEYS
    assert "aqi" not in FORECAST_METRIC_KEYS
    assert metric_units() == METRIC_UNITS
    assert METRIC_UNITS["traction_load_pct"] == "%"
    assert METRIC_UNITS["power_draw_kw"] == "kW"
    assert METRIC_UNITS["voltage_kv"] == "kV"
    assert ACCEPTED_QUALITY_VALUES == frozenset({"good"})
    assert MIN_SPAN_FOR_POC_READY == timedelta(hours=2)
    assert MIN_RESAMPLED_POINTS_FOR_POC == 10
    assert PREFERRED_RESAMPLE_FREQ == "1min"
    assert FALLBACK_RESAMPLE_FREQ == "1s"
    assert DEFAULT_FORECAST_HORIZON == timedelta(hours=1)
    assert DEFAULT_FORECAST_INTERVAL == "1min"
    assert MIN_TRAINING_POINTS_PROPHET == 10
    assert (
        PROPHET_RAIL_TRACTION_LOAD_ARTIFACT_TEMPLATE
        == "prophet_rail_traction_load_{asset_id}.pkl"
    )
    assert (
        XGBOOST_RAIL_SIGNALLING_PDM_ARTIFACT_NAME
        == "xgboost_rail_signalling_pdm.pkl"
    )
    assert TRACTION_SUBSTATION_ASSET_TYPE == "traction_substation"
    assert SIGNALLING_CABIN_ASSET_TYPE == "signalling_cabin"
    assert PDM_METRIC_KEYS == (
        "power_draw_kw",
        "signal_ok",
        "interlocking_ok",
    )


# ---------------------------------------------------------------------------
# Loader: Rail TRAC-* only — SIG/SID + peer utilities excluded
# ---------------------------------------------------------------------------


def test_resolve_traction_returns_trac_excludes_sig_sid() -> None:
    from app.domain.models import Asset

    seed_all()
    db = SessionLocal()
    try:
        ids = resolve_traction_substation_asset_ids(db)
        expected = {"TRAC-A-01", "TRAC-B-01", "TRAC-C-01", "TRAC-D-01"}
        assert set(ids) == expected
        assert all(aid.startswith("TRAC-") for aid in ids)
        assert set(ids).issubset(set(RAIL_ASSET_IDS))
        assert "SIG-A-01" not in ids
        assert "SID-A-01" not in ids

        zones = {a.zone_id for a in db.query(Asset).filter(Asset.id.in_(ids)).all()}
        assert zones == {"zone-a", "zone-b", "zone-c", "zone-d"}

        assert resolve_traction_substation_asset_ids(db, asset_id="SIG-A-01") == []
        assert resolve_traction_substation_asset_ids(db, asset_id="SID-C-01") == []
        assert resolve_traction_substation_asset_ids(db, asset_id="TRM-A-01") == []
        assert resolve_traction_substation_asset_ids(db, asset_id="FDR-A-01") == []
        assert resolve_traction_substation_asset_ids(db, zone_id="zone-c") == [
            "TRAC-C-01"
        ]

        sig_ids = resolve_signalling_cabin_asset_ids(db)
        assert set(sig_ids) == {
            "SIG-A-01",
            "SIG-B-01",
            "SIG-C-01",
            "SIG-D-01",
        }
        assert resolve_signalling_cabin_asset_ids(db, asset_id="TRAC-A-01") == []
        assert resolve_signalling_cabin_asset_ids(db, asset_id="SID-A-01") == []
        assert resolve_signalling_cabin_asset_ids(db, asset_id="FUEL-A-01") == []
    finally:
        db.close()


def test_loader_passes_rail_utility_and_forecast_metrics_only() -> None:
    seed_all()
    db = SessionLocal()
    try:
        captured: list[dict] = []

        def fake_history_rows(self, **kwargs):  # type: ignore[no-untyped-def]
            captured.append(kwargs)
            return []

        with patch(
            "app.ml.rail.loader.TelemetryRepository.history_rows",
            new=fake_history_rows,
        ):
            asset_ids, rows = load_traction_telemetry(db)
        assert set(asset_ids) == {
            "TRAC-A-01",
            "TRAC-B-01",
            "TRAC-C-01",
            "TRAC-D-01",
        }
        assert rows == []
        assert len(captured) == 4
        for kwargs in captured:
            assert kwargs["utility_kind"] == RAIL_UTILITY_KIND
            assert set(kwargs["metric_keys"]) == set(FORECAST_METRIC_KEYS)
            assert "signal_ok" not in kwargs["metric_keys"]
            assert "interlocking_ok" not in kwargs["metric_keys"]
            assert "substation_online" not in kwargs["metric_keys"]
            assert kwargs["asset_id"].startswith("TRAC-")
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Dataset preparation (synthetic — no DB writes)
# ---------------------------------------------------------------------------


def test_prepare_raw_frame_filters_poor_quality_and_normalizes_utc() -> None:
    db = MagicMock()
    builder = RailTractionDatasetBuilder(db)
    naive = datetime(2026, 11, 3, 12, 0, 0)
    rows = [
        {
            "asset_id": "TRAC-A-01",
            "metric_key": "traction_load_pct",
            "value": 48.0,
            "unit": "%",
            "quality": "good",
            "recorded_at": naive,
        },
        {
            "asset_id": "TRAC-A-01",
            "metric_key": "traction_load_pct",
            "value": 90.0,
            "unit": "%",
            "quality": "bad",
            "recorded_at": naive + timedelta(seconds=5),
        },
        {
            "asset_id": "TRAC-A-01",
            "metric_key": "traction_load_pct",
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
    builder = RailTractionDatasetBuilder(db)
    ts = _ts(0)
    group = pd.DataFrame(
        {
            "recorded_at": [ts, ts, ts + timedelta(seconds=5)],
            "metric_key": ["traction_load_pct"] * 3,
            "value": [40.0, 50.0, 60.0],
            "asset_id": ["TRAC-A-01"] * 3,
            "quality": ["good"] * 3,
        }
    )
    group["recorded_at"] = pd.to_datetime(group["recorded_at"], utc=True)
    wide = builder._pivot_asset(group, resample=False, freq=None)
    assert len(wide) == 2
    first = wide.iloc[0]
    assert abs(float(first["traction_load_pct"]) - 45.0) < 1e-9


def test_no_future_feature_backfill() -> None:
    """Feature values must not leak from the future into earlier timestamps."""
    db = MagicMock()
    builder = RailTractionDatasetBuilder(db)
    t0 = _ts(0)
    rows = []
    for i in range(5):
        rows.append(
            {
                "recorded_at": t0 + timedelta(seconds=i),
                "metric_key": "traction_load_pct",
                "value": 40.0 + i,
            }
        )
    # voltage_kv appears only from t=3 onward.
    for i in range(3, 5):
        rows.append(
            {
                "recorded_at": t0 + timedelta(seconds=i),
                "metric_key": "voltage_kv",
                "value": 25.0 + i * 0.1,
            }
        )
    group = pd.DataFrame(rows)
    group["recorded_at"] = pd.to_datetime(group["recorded_at"], utc=True)
    wide = builder._pivot_asset(group, resample=False, freq=None)
    early = wide[wide["time"] < t0 + timedelta(seconds=3)]
    assert not early.empty
    assert early["voltage_kv"].isna().all()
    late = wide[wide["time"] >= t0 + timedelta(seconds=3)]
    assert late["voltage_kv"].notna().all()
    assert not (early["voltage_kv"] == 25.3).any()


def test_build_keeps_assets_separate_trac_only() -> None:
    db = MagicMock()
    builder = RailTractionDatasetBuilder(db)
    rows_a = _raw_rows_for_trac("TRAC-A-01", n=6)
    rows_c = _raw_rows_for_trac("TRAC-C-01", n=6, start=_ts(1))

    def fake_load(*_a, **_k):  # type: ignore[no-untyped-def]
        return ["TRAC-A-01", "TRAC-C-01"], rows_a + rows_c

    with (
        patch("app.ml.rail.dataset.load_traction_telemetry", side_effect=fake_load),
        patch(
            "app.ml.rail.dataset.load_traction_context",
            side_effect=lambda _db, aid: {
                "asset_id": aid,
                "asset_name": aid,
                "zone_id": "zone-a" if aid.endswith("A-01") else "zone-c",
                "utility_kind": RAIL_UTILITY_KIND,
                "asset_type": TRACTION_SUBSTATION_ASSET_TYPE,
            },
        ),
    ):
        panel = builder.build(resample=False)

    assert set(panel["asset_id"]) == {"TRAC-A-01", "TRAC-C-01"}
    assert panel["utility_kind"].unique().tolist() == [RAIL_UTILITY_KIND]
    assert panel["asset_type"].unique().tolist() == [TRACTION_SUBSTATION_ASSET_TYPE]
    assert "SIG-A-01" not in set(panel["asset_id"])
    assert "SID-A-01" not in set(panel["asset_id"])
    assert panel.groupby("asset_id").size().min() >= 1
    for col in FORECAST_METRIC_KEYS:
        assert col in panel.columns


def test_empty_history_returns_empty_panel_and_insufficient_readiness() -> None:
    db = MagicMock()
    builder = RailTractionDatasetBuilder(
        db, readiness_threshold=timedelta(hours=2)
    )

    with (
        patch(
            "app.ml.rail.dataset.load_traction_telemetry",
            return_value=(["TRAC-A-01"], []),
        ),
        patch(
            "app.ml.rail.dataset.resolve_traction_substation_asset_ids",
            return_value=["TRAC-A-01"],
        ),
        patch(
            "app.ml.rail.dataset.load_traction_context",
            return_value={
                "asset_id": "TRAC-A-01",
                "asset_name": "Zone A Traction Substation",
                "zone_id": "zone-a",
                "utility_kind": RAIL_UTILITY_KIND,
                "asset_type": TRACTION_SUBSTATION_ASSET_TYPE,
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
    builder = RailTractionDatasetBuilder(
        db, readiness_threshold=timedelta(hours=2)
    )
    # ~55 seconds of dense ticks — far below 2h.
    rows = _raw_rows_for_trac("TRAC-B-01", n=12)

    with (
        patch(
            "app.ml.rail.dataset.load_traction_telemetry",
            return_value=(["TRAC-B-01"], rows),
        ),
        patch(
            "app.ml.rail.dataset.resolve_traction_substation_asset_ids",
            return_value=["TRAC-B-01"],
        ),
        patch(
            "app.ml.rail.dataset.load_traction_context",
            return_value={
                "asset_id": "TRAC-B-01",
                "asset_name": "Zone B Traction Substation",
                "zone_id": "zone-b",
                "utility_kind": RAIL_UTILITY_KIND,
                "asset_type": TRACTION_SUBSTATION_ASSET_TYPE,
            },
        ),
    ):
        report = builder.readiness_report(resample=True)

    assert len(report) == 1
    r = report[0]
    assert r.asset_id == "TRAC-B-01"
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
    builder = RailTractionDatasetBuilder(
        db, readiness_threshold=timedelta(hours=2)
    )
    # 2h+ of 1-minute traction load samples (synthetic — no wall-clock wait).
    start = _ts(0)
    rows = []
    for i in range(130):
        recorded = start + timedelta(minutes=i)
        rows.append(
            {
                "id": f"t-{i}",
                "sensor_id": "SNS-TRAC-D-01-traction_load_pct",
                "asset_id": "TRAC-D-01",
                "asset_name": "TRAC-D-01",
                "metric_key": "traction_load_pct",
                "value": 50.0 + (i % 10) * 0.5,
                "unit": "%",
                "quality": "good",
                "recorded_at": recorded,
            }
        )
        rows.append(
            {
                "id": f"p-{i}",
                "sensor_id": "SNS-TRAC-D-01-power_draw_kw",
                "asset_id": "TRAC-D-01",
                "asset_name": "TRAC-D-01",
                "metric_key": "power_draw_kw",
                "value": 90.0,
                "unit": "kW",
                "quality": "good",
                "recorded_at": recorded,
            }
        )

    with (
        patch(
            "app.ml.rail.dataset.load_traction_telemetry",
            return_value=(["TRAC-D-01"], rows),
        ),
        patch(
            "app.ml.rail.dataset.resolve_traction_substation_asset_ids",
            return_value=["TRAC-D-01"],
        ),
        patch(
            "app.ml.rail.dataset.load_traction_context",
            return_value={
                "asset_id": "TRAC-D-01",
                "asset_name": "Zone D Traction Substation",
                "zone_id": "zone-d",
                "utility_kind": RAIL_UTILITY_KIND,
                "asset_type": TRACTION_SUBSTATION_ASSET_TYPE,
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
    builder = RailTractionDatasetBuilder(db)
    with (
        patch(
            "app.ml.rail.dataset.resolve_traction_substation_asset_ids",
            return_value=[],
        ),
        patch(
            "app.ml.rail.dataset.load_traction_telemetry",
            return_value=([], []),
        ),
    ):
        report = builder.readiness_report(asset_id="SIG-A-01")
    assert len(report) == 1
    assert report[0].sufficient_history is False
    assert "not an eligible Rail traction_substation" in report[0].explanation


def test_timestamps_sorted_chronologically_per_asset() -> None:
    db = MagicMock()
    builder = RailTractionDatasetBuilder(db)
    rows = list(reversed(_raw_rows_for_trac("TRAC-A-01", n=8)))

    with (
        patch(
            "app.ml.rail.dataset.load_traction_telemetry",
            return_value=(["TRAC-A-01"], rows),
        ),
        patch(
            "app.ml.rail.dataset.load_traction_context",
            return_value={
                "asset_id": "TRAC-A-01",
                "asset_name": "A",
                "zone_id": "zone-a",
                "utility_kind": RAIL_UTILITY_KIND,
                "asset_type": TRACTION_SUBSTATION_ASSET_TYPE,
            },
        ),
    ):
        panel = builder.build(resample=False)

    times = list(panel["time"])
    assert times == sorted(times)


def test_peer_ml_packages_untouched_importable() -> None:
    from app.ml.airport.dataset import AirportHvacDatasetBuilder
    from app.ml.buildings.dataset import BuildingsHvacDatasetBuilder
    from app.ml.forecasting.dataset import ForecastDatasetBuilder
    from app.ml.gas.forecast_dataset import GasDemandDatasetBuilder
    from app.ml.power.forecast_dataset import PowerLoadDatasetBuilder
    from app.ml.renewables.dataset import RenewablesGenerationDatasetBuilder
    from app.ml.road.dataset import RoadCongestionDatasetBuilder

    assert AirportHvacDatasetBuilder is not None
    assert BuildingsHvacDatasetBuilder is not None
    assert ForecastDatasetBuilder is not None
    assert GasDemandDatasetBuilder is not None
    assert PowerLoadDatasetBuilder is not None
    assert RenewablesGenerationDatasetBuilder is not None
    assert RoadCongestionDatasetBuilder is not None


def test_package_public_surface_has_no_train_http() -> None:
    import app.ml.rail as rail_ml

    names = set(rail_ml.__all__)
    assert "RailTractionDatasetBuilder" in names
    assert "resolve_traction_substation_asset_ids" in names
    # U4.13.2 adds Prophet/Persistence forecast surface; U4.13.3 adds shared XGBoost PdM.
    assert "train_rail_traction_prophet" in names
    assert "predict_rail_traction_prophet" in names
    assert "train_rail_xgboost" in names
    assert "predict_rail_xgboost" in names
    assert "RailXGBoostArtifact" in names
    # No per-cabin / OI draft surface (OI arrives in U4.13.4).
    assert "train_rail_signalling_xgboost" not in names
    assert not any("router" in n.lower() for n in names)
