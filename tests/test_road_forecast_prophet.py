"""Phase R5.3 — Road Prophet congestion forecasting (fixture-driven)."""

from __future__ import annotations

import math
import pickle
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from app.ml.artifacts import (
    PROPHET_GAS_DEMAND_PATH,
    PROPHET_POWER_LOAD_PATH,
    PROPHET_WATER_PATH,
    prophet_road_congestion_path,
)
from app.ml.road.baselines import RoadForecastPoint, forecast_persistence
from app.ml.road.constants import (
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_FORECAST_INTERVAL,
    MIN_TRAINING_POINTS_PROPHET,
    MODEL_ID_PROPHET,
    MODEL_VERSION_ROAD_PROPHET,
    ROAD_UTILITY_KIND,
    TARGET_METRIC_KEY,
)
from app.ml.road.dataset import RoadAssetDataReadiness
from app.ml.road.prophet_model import (
    RoadProphetArtifactError,
    RoadProphetError,
    RoadProphetInsufficientHistoryError,
    _chronological_backtest,
    congestion_series_to_prophet_frame,
    load_road_prophet_artifact,
    predict_road_prophet,
    train_road_prophet,
)


def _series(
    values: list[float],
    *,
    asset_id: str = "RD-A-01",
    start: datetime | None = None,
    freq: str = "1min",
) -> pd.DataFrame:
    start = start or datetime(2026, 11, 3, 8, 0, tzinfo=timezone.utc)
    index = pd.date_range(start=start, periods=len(values), freq=freq, tz="UTC")
    return pd.DataFrame(
        {
            "time": index,
            TARGET_METRIC_KEY: values,
            "asset_id": asset_id,
        }
    )


def _long_series(asset_id: str = "RD-A-01", hours: int = 3) -> pd.DataFrame:
    n = hours * 60
    values = [
        0.25 + 0.05 * math.sin(i / 15.0) + 0.01 * (i % 7) / 7.0 for i in range(n)
    ]
    values = [min(1.0, max(0.0, v)) for v in values]
    return _series(values, asset_id=asset_id, freq="1min")


def _ready(asset_id: str = "RD-A-01", zone_id: str = "zone-a") -> RoadAssetDataReadiness:
    return RoadAssetDataReadiness(
        asset_id=asset_id,
        zone_id=zone_id,
        first_observed_at=datetime(2026, 11, 3, 8, 0, tzinfo=timezone.utc),
        last_observed_at=datetime(2026, 11, 3, 11, 0, tzinfo=timezone.utc),
        raw_reading_count=5000,
        resampled_observation_count=180,
        missing_data_pct=2.0,
        sampling_interval="1min",
        sufficient_history=True,
        observed_span_seconds=10800.0,
        readiness_threshold_seconds=7200.0,
        explanation="fixture ready",
    )


def _unready(asset_id: str = "RD-A-01") -> RoadAssetDataReadiness:
    return RoadAssetDataReadiness(
        asset_id=asset_id,
        zone_id="zone-a",
        first_observed_at=datetime(2026, 11, 3, 10, 0, tzinfo=timezone.utc),
        last_observed_at=datetime(2026, 11, 3, 10, 5, tzinfo=timezone.utc),
        raw_reading_count=40,
        resampled_observation_count=6,
        missing_data_pct=96.0,
        sampling_interval="1min",
        sufficient_history=False,
        observed_span_seconds=8800.0,
        readiness_threshold_seconds=7200.0,
        explanation="only 6 resampled points",
    )


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


def test_adapter_requires_columns() -> None:
    with pytest.raises(ValueError, match="time"):
        congestion_series_to_prophet_frame(pd.DataFrame({"x": [1], "y": [2]}))


def test_adapter_sorts_and_dedupes() -> None:
    ts = datetime(2026, 11, 3, 12, 0, tzinfo=timezone.utc)
    frame = pd.DataFrame(
        {
            "time": [ts + timedelta(minutes=1), ts, ts],
            TARGET_METRIC_KEY: [0.40, 0.20, 0.30],
            "asset_id": ["RD-A-01"] * 3,
        }
    )
    out = congestion_series_to_prophet_frame(frame)
    assert list(out["ds"]) == sorted(out["ds"].tolist())
    assert len(out) == 2
    assert abs(float(out.iloc[0]["y"]) - 0.25) < 1e-9


def test_adapter_rejects_invalid_congestion_values() -> None:
    start = datetime(2026, 11, 3, 10, 0, tzinfo=timezone.utc)
    frame = pd.DataFrame(
        {
            "time": pd.date_range(start=start, periods=5, freq="1min", tz="UTC"),
            TARGET_METRIC_KEY: [0.2, math.nan, math.inf, -0.1, 1.5],
            "asset_id": ["RD-A-01"] * 5,
        }
    )
    out = congestion_series_to_prophet_frame(frame)
    assert len(out) == 1
    assert float(out.iloc[0]["y"]) == pytest.approx(0.2)


def test_adapter_strips_timezone_for_prophet_ds() -> None:
    series = _series([0.2, 0.3, 0.4])
    out = congestion_series_to_prophet_frame(series)
    assert out["ds"].dt.tz is None


# ---------------------------------------------------------------------------
# Training gates
# ---------------------------------------------------------------------------


def test_insufficient_history_rejected(tmp_path: Path) -> None:
    series = _series([0.1, 0.2, 0.3, 0.4, 0.5])
    with pytest.raises(RoadProphetInsufficientHistoryError, match="Insufficient"):
        train_road_prophet(
            series,
            asset_id="RD-A-01",
            readiness=_ready(),
            require_readiness=True,
            artifact_dir=tmp_path,
        )


def test_readiness_failure_blocks_training(tmp_path: Path) -> None:
    series = _long_series()
    with pytest.raises(RoadProphetInsufficientHistoryError, match="readiness failure"):
        train_road_prophet(
            series,
            asset_id="RD-A-01",
            readiness=_unready(),
            require_readiness=True,
            artifact_dir=tmp_path,
        )


def test_missing_readiness_when_required(tmp_path: Path) -> None:
    with pytest.raises(RoadProphetInsufficientHistoryError, match="required"):
        train_road_prophet(
            _long_series(),
            asset_id="RD-A-01",
            readiness=None,
            require_readiness=True,
            artifact_dir=tmp_path,
        )


def test_empty_dataset_rejected(tmp_path: Path) -> None:
    empty = pd.DataFrame(columns=["time", TARGET_METRIC_KEY, "asset_id"])
    with pytest.raises(RoadProphetInsufficientHistoryError, match="Empty"):
        train_road_prophet(
            empty,
            asset_id="RD-A-01",
            readiness=_ready(),
            artifact_dir=tmp_path,
        )


def test_junction_asset_id_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="junctions"):
        train_road_prophet(
            _long_series(asset_id="JCT-A-01"),
            asset_id="JCT-A-01",
            readiness=_ready("JCT-A-01"),
            artifact_dir=tmp_path,
        )


def test_valid_rd_asset_accepted(tmp_path: Path) -> None:
    artifact = train_road_prophet(
        _long_series("RD-A-01"),
        asset_id="RD-A-01",
        readiness=_ready("RD-A-01"),
        artifact_dir=tmp_path,
    )
    assert artifact.asset_id == "RD-A-01"


def test_pop_asset_id_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="RD-"):
        train_road_prophet(
            _long_series(asset_id="POP-A-01"),
            asset_id="POP-A-01",
            require_readiness=False,
            artifact_dir=tmp_path,
        )


def test_arbitrary_non_road_id_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="RD-"):
        train_road_prophet(
            _long_series(asset_id="ASSET-99"),
            asset_id="ASSET-99",
            require_readiness=False,
            artifact_dir=tmp_path,
        )


def test_whitespace_asset_id_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="whitespace"):
        train_road_prophet(
            _long_series(),
            asset_id=" RD-A-01 ",
            require_readiness=False,
            artifact_dir=tmp_path,
        )


def test_readiness_asset_mismatch_rejected(tmp_path: Path) -> None:
    with pytest.raises(RoadProphetInsufficientHistoryError, match="does not match"):
        train_road_prophet(
            _long_series("RD-A-01"),
            asset_id="RD-A-01",
            readiness=_ready("RD-B-01"),
            require_readiness=True,
            artifact_dir=tmp_path,
        )


def test_min_points_enforced_when_readiness_bypassed(tmp_path: Path) -> None:
    short = _series([0.1] * 5)
    with pytest.raises(RoadProphetInsufficientHistoryError, match="Insufficient"):
        train_road_prophet(
            short,
            asset_id="RD-A-01",
            require_readiness=False,
            artifact_dir=tmp_path,
        )


def test_invalid_horizon_rejected(tmp_path: Path) -> None:
    artifact = train_road_prophet(
        _long_series(),
        asset_id="RD-A-01",
        readiness=_ready(),
        artifact_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="horizon"):
        predict_road_prophet(artifact, horizon=timedelta(0))


# ---------------------------------------------------------------------------
# Train / predict / artifacts
# ---------------------------------------------------------------------------


def test_train_predict_roundtrip(tmp_path: Path) -> None:
    path = prophet_road_congestion_path("RD-A-01", directory=tmp_path)
    artifact = train_road_prophet(
        _long_series("RD-A-01"),
        asset_id="RD-A-01",
        readiness=_ready("RD-A-01"),
        resample_freq="1min",
        artifact_path=path,
    )
    assert path.exists()
    assert artifact.model_version == MODEL_VERSION_ROAD_PROPHET
    assert artifact.asset_id == "RD-A-01"
    assert artifact.target_metric == TARGET_METRIC_KEY
    assert artifact.training_metadata["prophet"]["daily_seasonality"] is False
    assert artifact.training_metadata["prophet"]["weekly_seasonality"] is False
    assert artifact.training_metadata["prophet"]["yearly_seasonality"] is False
    assert int(artifact.training_window["rows"]) >= MIN_TRAINING_POINTS_PROPHET

    loaded = load_road_prophet_artifact(path, expected_asset_id="RD-A-01")
    fc = predict_road_prophet(
        loaded,
        horizon=DEFAULT_FORECAST_HORIZON,
        interval=DEFAULT_FORECAST_INTERVAL,
    )
    assert fc.status == "ok"
    assert fc.model_id == MODEL_ID_PROPHET
    assert len(fc.points) == 60  # 1h @ 1min
    times = [p.timestamp for p in fc.points]
    assert times == sorted(times)
    assert fc.origin_time is not None
    assert times[0] > fc.origin_time
    for p in fc.points:
        assert 0.0 <= p.predicted_congestion <= 1.0
        assert p.predicted_lower is not None and p.predicted_upper is not None
        assert p.predicted_lower <= p.predicted_congestion <= p.predicted_upper
        assert p.timestamp.tzinfo is not None
        assert p.model_id == MODEL_ID_PROPHET


def test_independent_models_for_two_segments(tmp_path: Path) -> None:
    a = train_road_prophet(
        _long_series("RD-A-01"),
        asset_id="RD-A-01",
        readiness=_ready("RD-A-01", "zone-a"),
        artifact_dir=tmp_path,
    )
    # Distinct level pattern for B.
    b_values = [0.70 + 0.02 * math.sin(i / 20.0) for i in range(180)]
    b_values = [min(1.0, max(0.0, v)) for v in b_values]
    b_hist = _series(b_values, asset_id="RD-B-01")
    b = train_road_prophet(
        b_hist,
        asset_id="RD-B-01",
        readiness=_ready("RD-B-01", "zone-b"),
        artifact_dir=tmp_path,
    )
    assert a.asset_id != b.asset_id
    path_a = prophet_road_congestion_path("RD-A-01", directory=tmp_path)
    path_b = prophet_road_congestion_path("RD-B-01", directory=tmp_path)
    assert path_a != path_b
    assert path_a.exists() and path_b.exists()
    loaded_b = load_road_prophet_artifact(path_b, expected_asset_id="RD-B-01")
    assert loaded_b.asset_id == "RD-B-01"


def test_artifact_asset_mismatch(tmp_path: Path) -> None:
    path = prophet_road_congestion_path("RD-A-01", directory=tmp_path)
    train_road_prophet(
        _long_series("RD-A-01"),
        asset_id="RD-A-01",
        readiness=_ready("RD-A-01"),
        artifact_path=path,
    )
    with pytest.raises(RoadProphetArtifactError, match="mismatch"):
        load_road_prophet_artifact(path, expected_asset_id="RD-B-01")


def test_missing_artifact(tmp_path: Path) -> None:
    missing = tmp_path / "missing.pkl"
    with pytest.raises(RoadProphetArtifactError, match="not found"):
        load_road_prophet_artifact(missing, expected_asset_id="RD-A-01")


def test_corrupt_artifact(tmp_path: Path) -> None:
    path = tmp_path / "bad.pkl"
    path.write_bytes(b"not-a-pickle")
    with pytest.raises(RoadProphetArtifactError, match="Corrupt"):
        load_road_prophet_artifact(path)


def test_incompatible_payload(tmp_path: Path) -> None:
    path = tmp_path / "incompat.pkl"
    with path.open("wb") as fh:
        pickle.dump({"not_model": 1}, fh)
    with pytest.raises(RoadProphetArtifactError, match="Incompatible"):
        load_road_prophet_artifact(path)


def _complete_payload(**overrides):
    base = {
        "model": object(),
        "model_version": MODEL_VERSION_ROAD_PROPHET,
        "asset_id": "RD-A-01",
        "trained_at": datetime(2026, 11, 3, tzinfo=timezone.utc),
        "training_window": {"rows": 10},
        "resample_freq": "1min",
        "target_metric": TARGET_METRIC_KEY,
        "utility_kind": ROAD_UTILITY_KIND,
        "zone_id": "zone-a",
        "training_metadata": {},
    }
    base.update(overrides)
    return base


def _write_payload(tmp_path: Path, name: str, payload: dict) -> Path:
    path = tmp_path / name
    with path.open("wb") as fh:
        pickle.dump(payload, fh)
    return path


def test_load_rejects_missing_target_metric(tmp_path: Path) -> None:
    payload = _complete_payload()
    del payload["target_metric"]
    path = _write_payload(tmp_path, "missing_target.pkl", payload)
    with pytest.raises(RoadProphetArtifactError, match="missing required field 'target_metric'"):
        load_road_prophet_artifact(path)


def test_load_rejects_null_target_metric(tmp_path: Path) -> None:
    path = _write_payload(tmp_path, "null_target.pkl", _complete_payload(target_metric=None))
    with pytest.raises(RoadProphetArtifactError, match="target_metric.*null"):
        load_road_prophet_artifact(path)


def test_load_rejects_incorrect_target_metric(tmp_path: Path) -> None:
    path = _write_payload(
        tmp_path, "bad_target.pkl", _complete_payload(target_metric="avg_speed_kmh")
    )
    with pytest.raises(RoadProphetArtifactError, match="target_metric mismatch"):
        load_road_prophet_artifact(path)


def test_load_rejects_missing_utility_kind(tmp_path: Path) -> None:
    payload = _complete_payload()
    del payload["utility_kind"]
    path = _write_payload(tmp_path, "missing_util.pkl", payload)
    with pytest.raises(RoadProphetArtifactError, match="missing required field 'utility_kind'"):
        load_road_prophet_artifact(path)


def test_load_rejects_null_utility_kind(tmp_path: Path) -> None:
    path = _write_payload(tmp_path, "null_util.pkl", _complete_payload(utility_kind=None))
    with pytest.raises(RoadProphetArtifactError, match="utility_kind.*null"):
        load_road_prophet_artifact(path)


def test_load_rejects_incorrect_utility_kind(tmp_path: Path) -> None:
    path = _write_payload(
        tmp_path, "bad_util.pkl", _complete_payload(utility_kind="power")
    )
    with pytest.raises(RoadProphetArtifactError, match="utility_kind mismatch"):
        load_road_prophet_artifact(path)


def test_load_rejects_missing_model_version(tmp_path: Path) -> None:
    payload = _complete_payload()
    del payload["model_version"]
    path = _write_payload(tmp_path, "missing_ver.pkl", payload)
    with pytest.raises(RoadProphetArtifactError, match="missing required field 'model_version'"):
        load_road_prophet_artifact(path)


def test_load_rejects_unsupported_model_version(tmp_path: Path) -> None:
    path = _write_payload(
        tmp_path, "bad_ver.pkl", _complete_payload(model_version="road_congestion_prophet_v0")
    )
    with pytest.raises(RoadProphetArtifactError, match="Unsupported Road Prophet model_version"):
        load_road_prophet_artifact(path)


def test_load_valid_complete_artifact(tmp_path: Path) -> None:
    # Train a real complete artifact then reload without expected_asset_id (optional).
    path = prophet_road_congestion_path("RD-A-01", directory=tmp_path)
    train_road_prophet(
        _long_series("RD-A-01"),
        asset_id="RD-A-01",
        readiness=_ready("RD-A-01"),
        artifact_path=path,
    )
    loaded = load_road_prophet_artifact(path)
    assert loaded.asset_id == "RD-A-01"
    assert loaded.target_metric == TARGET_METRIC_KEY
    assert loaded.utility_kind == ROAD_UTILITY_KIND
    assert loaded.model_version == MODEL_VERSION_ROAD_PROPHET


def test_train_at_minimum_history_empty_validation_explained(tmp_path: Path) -> None:
    values = [0.20 + 0.01 * (i % 3) for i in range(MIN_TRAINING_POINTS_PROPHET)]
    history = _series(values)
    artifact = train_road_prophet(
        history,
        asset_id="RD-A-01",
        require_readiness=False,
        artifact_dir=tmp_path,
    )
    assert artifact.training_window["rows"] == MIN_TRAINING_POINTS_PROPHET
    assert artifact.training_metadata["validation_metrics"] == {}
    assert "insufficient history for chronological holdout" in (
        artifact.training_metadata["validation_note"] or ""
    )


def test_backtest_timestamp_alignment_regular() -> None:
    frame = congestion_series_to_prophet_frame(_long_series(hours=2))
    metrics, note = _chronological_backtest(frame, resample_freq="1min")
    assert metrics
    assert metrics.get("alignment") == "timestamp_inner_join_on_ds"
    assert metrics["holdout_rows"] > 0
    assert "timestamp-aligned" in note


def test_backtest_no_matching_timestamps() -> None:
    frame = congestion_series_to_prophet_frame(_long_series(hours=2))

    class _FakeModel:
        def fit(self, _df):  # type: ignore[no-untyped-def]
            return self

        def make_future_dataframe(self, periods, freq):  # type: ignore[no-untyped-def]
            # Future grid far from any holdout ds → empty timestamp join.
            return pd.DataFrame(
                {
                    "ds": pd.date_range(
                        "2099-01-01", periods=max(1, periods) + 1, freq=freq
                    )
                }
            )

        def predict(self, future):  # type: ignore[no-untyped-def]
            out = future.copy()
            out["yhat"] = 0.3
            return out

    with patch("app.ml.road.prophet_model._build_prophet", return_value=_FakeModel()):
        metrics, note = _chronological_backtest(frame, resample_freq="1min")
    assert metrics == {}
    assert "no matching timestamps" in note


def test_backtest_irregular_alignment_by_ds() -> None:
    # Build a frame with irregular gaps; join must use ds not position.
    start = datetime(2026, 11, 3, 8, 0)
    times = [start + timedelta(minutes=i) for i in range(40)]
    # Drop mid points to create irregular cadence after conversion.
    drop = {3, 7, 11, 20}
    times = [t for i, t in enumerate(times) if i not in drop]
    values = [0.25 + 0.01 * (i % 4) for i in range(len(times))]
    series = pd.DataFrame(
        {
            "time": [t.replace(tzinfo=timezone.utc) for t in times],
            TARGET_METRIC_KEY: values,
            "asset_id": ["RD-A-01"] * len(times),
        }
    )
    frame = congestion_series_to_prophet_frame(series)
    metrics, note = _chronological_backtest(frame, resample_freq="1min")
    # May succeed or return empty join note depending on Prophet future grid;
    # never fabricate metrics without alignment metadata when non-empty.
    if metrics:
        assert metrics.get("alignment") == "timestamp_inner_join_on_ds"
        assert metrics["holdout_rows"] >= 1
        assert "timestamp-aligned" in note
    else:
        assert isinstance(note, str) and note


def test_r52_contract_compatibility(tmp_path: Path) -> None:
    artifact = train_road_prophet(
        _long_series("RD-C-01"),
        asset_id="RD-C-01",
        readiness=_ready("RD-C-01", "zone-c"),
        artifact_dir=tmp_path,
    )
    fc = predict_road_prophet(artifact, horizon=timedelta(minutes=5))
    assert hasattr(fc, "to_dict")
    payload = fc.to_dict()
    assert payload["status"] == "ok"
    assert "points" in payload
    point = fc.points[0]
    assert isinstance(point, RoadForecastPoint)
    # Baseline consumer can ignore optional bounds.
    baseline = forecast_persistence(
        _long_series("RD-C-01"),
        asset_id="RD-C-01",
        horizon=timedelta(minutes=5),
    )
    assert baseline.points[0].predicted_lower is None
    assert set(point.to_dict().keys()) >= {
        "asset_id",
        "timestamp",
        "horizon",
        "predicted_congestion",
        "model_id",
    }


def test_prophet_training_failure_surfaced(tmp_path: Path) -> None:
    series = _long_series()

    class _Boom:
        def fit(self, *_a, **_k):  # type: ignore[no-untyped-def]
            raise RuntimeError("boom")

    with patch("app.ml.road.prophet_model._build_prophet", return_value=_Boom()):
        with pytest.raises(RoadProphetError, match="training failed"):
            train_road_prophet(
                series,
                asset_id="RD-A-01",
                readiness=_ready(),
                artifact_dir=tmp_path,
            )


def test_sibling_prophet_artifact_paths_untouched() -> None:
    assert PROPHET_WATER_PATH.name == "prophet_water.pkl"
    assert PROPHET_POWER_LOAD_PATH.name == "prophet_power_load.pkl"
    assert PROPHET_GAS_DEMAND_PATH.name == "prophet_gas_demand.pkl"
    road = prophet_road_congestion_path("RD-D-01")
    assert "prophet_road_congestion_RD-D-01.pkl" in str(road)


def test_no_seasonality_enabled_in_config(tmp_path: Path) -> None:
    artifact = train_road_prophet(
        _long_series(),
        asset_id="RD-A-01",
        readiness=_ready(),
        artifact_dir=tmp_path,
    )
    cfg = artifact.training_metadata["prophet"]
    assert cfg["daily_seasonality"] is False
    assert cfg["weekly_seasonality"] is False
    assert cfg["yearly_seasonality"] is False


def test_water_power_gas_prophet_modules_importable() -> None:
    from app.ml.forecasting.prophet_model import train_prophet
    from app.ml.gas.prophet_model import train_gas_prophet
    from app.ml.power.prophet_model import train_power_prophet

    assert train_prophet is not None
    assert train_gas_prophet is not None
    assert train_power_prophet is not None
