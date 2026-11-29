"""Phase R5.4 — Three-model chronological Road forecast evaluation (fixtures)."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from app.ml.artifacts import ARTIFACT_DIR
from app.ml.road.baselines import RoadBaselineForecast, RoadForecastPoint, prepare_congestion_series
from app.ml.road.constants import (
    MODEL_ID_MOVING_AVERAGE,
    MODEL_ID_PERSISTENCE,
    MODEL_ID_PROPHET,
    TARGET_METRIC_KEY,
)
from app.ml.road.dataset import RoadAssetDataReadiness
from app.ml.road.evaluation import (
    OPTIONAL_HORIZON_STEPS,
    PRIMARY_HORIZON_STEPS,
    evaluate_panel_three_models,
    evaluate_three_models_chronological,
    evaluate_three_models_multi_horizon,
)
from app.ml.road.prophet_model import RoadProphetError, RoadProphetInsufficientHistoryError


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


def _ready(asset_id: str = "RD-A-01") -> RoadAssetDataReadiness:
    return RoadAssetDataReadiness(
        asset_id=asset_id,
        zone_id="zone-a",
        first_observed_at=datetime(2026, 11, 3, 8, 0, tzinfo=timezone.utc),
        last_observed_at=datetime(2026, 11, 3, 12, 0, tzinfo=timezone.utc),
        raw_reading_count=1000,
        resampled_observation_count=180,
        missing_data_pct=2.0,
        sampling_interval="1min",
        sufficient_history=True,
        observed_span_seconds=14400.0,
        readiness_threshold_seconds=7200.0,
        explanation="fixture ready",
    )


def _unready(asset_id: str = "RD-A-01") -> RoadAssetDataReadiness:
    return RoadAssetDataReadiness(
        asset_id=asset_id,
        zone_id="zone-a",
        first_observed_at=datetime(2026, 11, 3, 10, 0, tzinfo=timezone.utc),
        last_observed_at=datetime(2026, 11, 3, 10, 5, tzinfo=timezone.utc),
        raw_reading_count=20,
        resampled_observation_count=6,
        missing_data_pct=95.0,
        sampling_interval="1min",
        sufficient_history=False,
        observed_span_seconds=8800.0,
        readiness_threshold_seconds=7200.0,
        explanation="Observed span meets threshold but only 6 resampled points.",
    )


def _mock_prophet_ok(level: float = 0.40):
    """Return train/predict side effects that emit a constant Prophet forecast."""

    def train(history, *, asset_id, artifact_path=None, **kwargs):
        series = prepare_congestion_series(history, asset_id=asset_id)
        end = series["time"].iloc[-1].to_pydatetime()
        artifact = MagicMock()
        artifact.asset_id = asset_id
        artifact.training_window = {
            "end": end,
            "rows": len(series),
        }
        artifact.resample_freq = "1min"
        # Persist a tiny marker only when a path is supplied (tmp eval dir).
        if artifact_path is not None:
            path = Path(artifact_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture-artifact")
        train.calls.append(
            {
                "asset_id": asset_id,
                "rows": len(series),
                "end": end,
                "path": artifact_path,
                "require_readiness": kwargs.get("require_readiness"),
            }
        )
        return artifact

    train.calls = []

    def predict(artifact, *, horizon, interval=None):
        origin = artifact.training_window["end"]
        if origin.tzinfo is None:
            origin = origin.replace(tzinfo=timezone.utc)
        # Produce enough 1-min points to cover common horizons.
        steps = max(1, int(round(horizon.total_seconds() / 60.0)))
        points = tuple(
            RoadForecastPoint(
                asset_id=artifact.asset_id,
                timestamp=origin + timedelta(minutes=k),
                horizon=f"{k}min",
                predicted_congestion=float(level),
                model_id=MODEL_ID_PROPHET,
            )
            for k in range(1, steps + 1)
        )
        return RoadBaselineForecast(
            asset_id=artifact.asset_id,
            model_id=MODEL_ID_PROPHET,
            status="ok",
            generated_at=datetime.now(timezone.utc),
            origin_time=origin,
            forecast_horizon=f"{steps}min @ 1min",
            forecast_interval=interval or "1min",
            points=points,
            source_observation_count=int(artifact.training_window["rows"]),
        )

    return train, predict


# ---------------------------------------------------------------------------
# Core fairness / metrics
# ---------------------------------------------------------------------------


def test_constant_series_near_zero_errors(tmp_path: Path) -> None:
    history = _series([0.40] * 40)
    train, predict = _mock_prophet_ok(0.40)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            horizon_steps=1,
            artifact_parent=tmp_path,
        )
    assert result.status == "ok"
    assert result.evaluation_mode == "fixture"
    assert result.paired_sample_count == result.candidate_origins
    assert result.persistence.mae == pytest.approx(0.0, abs=1e-9)
    assert result.moving_average.mae == pytest.approx(0.0, abs=1e-9)
    assert result.prophet.mae == pytest.approx(0.0, abs=1e-9)
    assert result.persistence.sample_count == result.moving_average.sample_count
    assert result.prophet.sample_count == result.persistence.sample_count


def test_rising_congestion_paired_metrics(tmp_path: Path) -> None:
    values = [min(1.0, 0.05 + 0.02 * i) for i in range(50)]
    history = _series(values)
    train, predict = _mock_prophet_ok(0.50)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    assert result.status == "ok"
    assert result.paired_sample_count > 0
    # Rising series → persistence has positive error; metrics are defined & finite.
    assert result.persistence.mae is not None and result.persistence.mae >= 0.0
    assert result.moving_average.mae is not None
    assert result.prophet.mae is not None
    # Do not assert a model "winner" — only that ranking inputs are paired.
    assert result.persistence.sample_count == result.prophet.sample_count


def test_congestion_increase_then_recovery(tmp_path: Path) -> None:
    values = [0.20] * 20 + [0.55, 0.70, 0.85, 0.90, 0.75, 0.55, 0.35, 0.25] + [0.22] * 12
    history = _series(values, asset_id="RD-B-01")
    train, predict = _mock_prophet_ok(0.30)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-B-01",
            require_readiness=False,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    assert result.status == "ok"
    assert result.paired_sample_count > 0
    assert result.excluded_origin_count == 0


def test_lane_restriction_style_pattern(tmp_path: Path) -> None:
    # Abrupt congestion rise (lane cut) then partial recovery — synthetic POC.
    values = [0.25] * 15 + [0.80] * 8 + [0.55] * 8 + [0.35] * 9
    history = _series(values, asset_id="RD-C-01")
    train, predict = _mock_prophet_ok(0.45)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-C-01",
            require_readiness=False,
            ma_window=4,
            artifact_parent=tmp_path,
        )
    assert result.asset_id == "RD-C-01"
    assert result.status == "ok"
    assert result.paired_sample_count == len(result.paired_timestamps)


def test_irregular_timestamps_require_exact_alignment(tmp_path: Path) -> None:
    start = datetime(2026, 11, 3, 8, 0, tzinfo=timezone.utc)
    times = [start + timedelta(minutes=i) for i in range(40)]
    # Drop mid-series timestamps → wall-clock horizon often ≠ positional target.
    drop = {5, 12, 27}
    times = [t for i, t in enumerate(times) if i not in drop]
    values = [0.30 + 0.01 * (i % 5) for i in range(len(times))]
    history = pd.DataFrame(
        {
            "time": times,
            TARGET_METRIC_KEY: values,
            "asset_id": ["RD-A-01"] * len(times),
        }
    )
    train, predict = _mock_prophet_ok(0.32)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    # Mismatched wall-clock vs irregular targets must not invent paired metrics.
    assert result.candidate_origins == (
        result.paired_sample_count + result.excluded_origin_count
    )
    assert result.persistence.sample_count == result.moving_average.sample_count
    assert result.moving_average.sample_count == result.prophet.sample_count
    if result.paired_sample_count:
        assert list(result.paired_timestamps) == sorted(result.paired_timestamps)
    else:
        assert result.status == "insufficient_data"
        assert result.persistence.mae is None


def test_identical_paired_timestamps_across_models(tmp_path: Path) -> None:
    history = _series([0.10 + 0.01 * i for i in range(45)])
    train, predict = _mock_prophet_ok(0.25)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    assert result.paired_sample_count > 0
    assert result.persistence.sample_count == result.paired_sample_count
    assert result.moving_average.sample_count == result.paired_sample_count
    assert result.prophet.sample_count == result.paired_sample_count
    assert len(result.paired_timestamps) == result.paired_sample_count


def test_no_future_leakage_into_prophet_training(tmp_path: Path) -> None:
    history = _series([0.20 + 0.005 * i for i in range(40)])
    series = prepare_congestion_series(history, asset_id="RD-A-01")
    train, predict = _mock_prophet_ok(0.30)

    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            horizon_steps=1,
            artifact_parent=tmp_path,
        )

    assert result.status == "ok"
    assert train.calls
    # Each train end must be strictly before its paired target timestamp.
    # Reconstruct candidate targets the same way the evaluator does.
    n = len(series)
    holdout = max(5, int(n * 0.20))
    split = n - holdout
    target_times = [
        series["time"].iloc[i].to_pydatetime().astimezone(timezone.utc)
        for i in range(split, n)
    ]
    assert len(train.calls) == len(target_times)
    for call, target in zip(train.calls, target_times, strict=True):
        end = call["end"]
        if end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)
        else:
            end = end.astimezone(timezone.utc)
        assert end < target
        assert call["require_readiness"] is False


def test_prophet_retrained_at_each_evaluation_origin(tmp_path: Path) -> None:
    history = _series([0.35] * 35)
    train, predict = _mock_prophet_ok(0.35)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    assert result.candidate_origins >= 5
    assert len(train.calls) == result.candidate_origins
    # Distinct prefixes: each successive origin includes one more observation.
    rows = [c["rows"] for c in train.calls]
    assert rows == sorted(rows)
    assert rows == list(range(rows[0], rows[0] + len(rows)))


def test_moving_average_insufficient_window_excludes_from_pair(tmp_path: Path) -> None:
    # Short series relative to a large MA window → MA insufficient at every origin.
    history = _series([0.25] * 25)
    train, predict = _mock_prophet_ok(0.25)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=50,  # larger than any origin prefix
            min_holdout_points=5,
            min_train_points=10,
            artifact_parent=tmp_path,
        )
    assert result.candidate_origins > 0
    assert result.paired_sample_count == 0
    assert result.excluded_origin_count == result.candidate_origins
    assert result.moving_average.status == "insufficient_history"
    assert result.moving_average.insufficient_history_count == result.candidate_origins
    assert result.moving_average.mae is None
    assert result.persistence.mae is None  # no paired metrics
    # Persistence/Prophet may execute successfully but remain unpaired.
    assert result.persistence.status == "ok"
    assert result.prophet.status == "ok"
    assert "comparative" in (result.persistence.explanation or "").lower()


def test_prophet_training_failure_status(tmp_path: Path) -> None:
    history = _series([0.30] * 40)

    def boom(*_args, **_kwargs):
        raise RoadProphetError("simulated fit failure")

    with patch("app.ml.road.evaluation.train_road_prophet", side_effect=boom):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    assert result.paired_sample_count == 0
    assert result.prophet.status == "training_failed"
    assert result.prophet.training_failed_count == result.candidate_origins
    assert result.prophet.mae is None


def test_prophet_insufficient_history_on_short_prefix(tmp_path: Path) -> None:
    history = _series([0.22] * 30)

    def refuse(*_args, **_kwargs):
        raise RoadProphetInsufficientHistoryError("too few points")

    with patch("app.ml.road.evaluation.train_road_prophet", side_effect=refuse):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    assert result.prophet.status == "insufficient_history"
    assert result.prophet.insufficient_history_count == result.candidate_origins
    assert result.status == "insufficient_data"


def test_mae_rmse_manual_recompute(tmp_path: Path) -> None:
    values = [0.10] * 20 + [0.50, 0.60, 0.70, 0.80, 0.90]
    history = _series(values)
    # Prophet returns persistence-like last value via mock that reads hist end...
    # Use a fixed level and recompute only persistence against the evaluator output.
    train, predict = _mock_prophet_ok(0.55)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=3,
            horizon_steps=1,
            holdout_fraction=0.2,
            min_holdout_points=5,
            min_train_points=10,
            artifact_parent=tmp_path,
        )
    assert result.status == "ok"
    series = prepare_congestion_series(history, asset_id="RD-A-01")
    n = len(series)
    holdout = max(5, int(n * 0.2))
    split = n - holdout
    y_true: list[float] = []
    y_hat: list[float] = []
    for i in range(split, n):
        origin_idx = i - 1
        hist_len = origin_idx + 1
        if hist_len < 3:
            continue
        y_true.append(float(series[TARGET_METRIC_KEY].iloc[i]))
        y_hat.append(float(series[TARGET_METRIC_KEY].iloc[origin_idx]))
    err = np.asarray(y_hat) - np.asarray(y_true)
    expected_mae = round(float(np.mean(np.abs(err))), 6)
    expected_rmse = round(float(np.sqrt(np.mean(err**2))), 6)
    assert result.persistence.mae == pytest.approx(expected_mae)
    assert result.persistence.rmse == pytest.approx(expected_rmse)


def test_per_asset_isolation(tmp_path: Path) -> None:
    a = _series([0.20] * 40, asset_id="RD-A-01")
    b = _series([0.80] * 40, asset_id="RD-B-01")
    panel = pd.concat([a, b], ignore_index=True)
    train, predict = _mock_prophet_ok(0.50)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        results = evaluate_panel_three_models(
            panel,
            require_readiness=False,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    by_id = {r.asset_id: r for r in results}
    assert set(by_id) == {"RD-A-01", "RD-B-01"}
    assert by_id["RD-A-01"].status == "ok"
    assert by_id["RD-B-01"].status == "ok"
    # Constant per asset → near-zero baseline errors (Prophet mock is mid-level).
    assert by_id["RD-A-01"].persistence.mae == pytest.approx(0.0, abs=1e-9)
    assert by_id["RD-B-01"].persistence.mae == pytest.approx(0.0, abs=1e-9)
    # Ensure train calls never mixed asset ids incorrectly.
    assert {c["asset_id"] for c in train.calls} == {"RD-A-01", "RD-B-01"}


def test_outer_readiness_failure_blocks_without_metrics(tmp_path: Path) -> None:
    history = _series([0.40] * 50)
    train, predict = _mock_prophet_ok(0.40)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train) as train_mock,
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            readiness=_unready("RD-A-01"),
            require_readiness=True,
            artifact_parent=tmp_path,
        )
    assert result.status == "insufficient_history"
    assert result.evaluation_mode == "live"
    assert result.persistence.mae is None
    assert result.moving_average.mae is None
    assert result.prophet.mae is None
    assert result.paired_sample_count == 0
    assert train_mock.call_count == 0
    assert "R5.1 readiness failure" in (result.explanation or "")


def test_missing_readiness_blocks_live_path(tmp_path: Path) -> None:
    history = _series([0.40] * 40)
    result = evaluate_three_models_chronological(
        history,
        asset_id="RD-A-01",
        readiness=None,
        require_readiness=True,
        artifact_parent=tmp_path,
    )
    assert result.status == "insufficient_history"
    assert "required" in (result.explanation or "").lower()


def test_live_ready_path_runs_with_readiness(tmp_path: Path) -> None:
    history = _series([0.40] * 40)
    train, predict = _mock_prophet_ok(0.40)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            readiness=_ready("RD-A-01"),
            require_readiness=True,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    assert result.evaluation_mode == "live"
    assert result.status == "ok"


def test_multi_horizon_timestamp_alignment(tmp_path: Path) -> None:
    history = _series([0.30] * 80)
    train, predict = _mock_prophet_ok(0.30)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        results = evaluate_three_models_multi_horizon(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            horizons=(1, 5, 15),
            ma_window=5,
            artifact_parent=tmp_path,
        )
    assert [r.horizon_steps for r in results] == [1, 5, 15]
    for r in results:
        assert r.horizon_steps in {1, 5, 15}
        if r.status == "ok":
            assert r.paired_sample_count > 0
            assert r.persistence.sample_count == r.prophet.sample_count
            assert len(r.paired_timestamps) == r.paired_sample_count


def test_optional_horizon_constants() -> None:
    assert PRIMARY_HORIZON_STEPS == 1
    assert OPTIONAL_HORIZON_STEPS == (5, 15, 60)


def test_temp_artifacts_cleaned_no_production_writes(tmp_path: Path) -> None:
    history = _series([0.40] * 35, asset_id="RD-D-01")
    before = {
        p.name for p in ARTIFACT_DIR.glob("prophet_road_congestion_*.pkl")
    } if ARTIFACT_DIR.exists() else set()

    train, predict = _mock_prophet_ok(0.40)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-D-01",
            require_readiness=False,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    assert result.status == "ok"
    assert train.calls
    for call in train.calls:
        path = Path(call["path"])
        assert tmp_path == path or tmp_path in path.parents
        # TemporaryDirectory removes contents after the evaluator returns.
        assert not path.exists()

    after = {
        p.name for p in ARTIFACT_DIR.glob("prophet_road_congestion_*.pkl")
    } if ARTIFACT_DIR.exists() else set()
    assert after == before


def test_failed_assets_not_silently_skipped(tmp_path: Path) -> None:
    a = _series([0.20] * 40, asset_id="RD-A-01")
    train, predict = _mock_prophet_ok(0.20)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        results = evaluate_panel_three_models(
            a,
            asset_ids=["RD-A-01", "RD-D-01"],
            readiness_by_asset={
                "RD-A-01": _ready("RD-A-01"),
                "RD-D-01": _unready("RD-D-01"),
            },
            require_readiness=True,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    by_id = {r.asset_id: r for r in results}
    assert by_id["RD-A-01"].status == "ok"
    assert by_id["RD-D-01"].status == "insufficient_history"
    assert by_id["RD-D-01"].prophet.mae is None


def test_model_unavailable_when_prophet_returns_empty_points(tmp_path: Path) -> None:
    history = _series([0.33] * 40)

    def train(history, *, asset_id, artifact_path=None, **kwargs):
        artifact = MagicMock()
        artifact.asset_id = asset_id
        artifact.training_window = {
            "end": prepare_congestion_series(history, asset_id=asset_id)["time"]
            .iloc[-1]
            .to_pydatetime(),
            "rows": 10,
        }
        return artifact

    def predict(artifact, *, horizon, interval=None):
        return RoadBaselineForecast(
            asset_id=artifact.asset_id,
            model_id=MODEL_ID_PROPHET,
            status="ok",
            generated_at=datetime.now(timezone.utc),
            origin_time=None,
            forecast_horizon="1min",
            forecast_interval="1min",
            points=(),
            explanation="empty",
        )

    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    assert result.prophet.status == "model_unavailable"
    assert result.prophet.model_unavailable_count == result.candidate_origins
    assert result.paired_sample_count == 0


def test_readiness_asset_mismatch_blocks_without_prophet(tmp_path: Path) -> None:
    history = _series([0.40] * 40)
    train, predict = _mock_prophet_ok(0.40)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train) as train_mock,
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            readiness=_ready("RD-B-01"),
            require_readiness=True,
            artifact_parent=tmp_path,
        )
    assert result.status == "insufficient_history"
    assert "does not match" in (result.explanation or "")
    assert train_mock.call_count == 0
    assert result.prophet.mae is None


def test_horizon_one_timestamp_alignment(tmp_path: Path) -> None:
    history = _series([0.40] * 40)
    series = prepare_congestion_series(history, asset_id="RD-A-01")
    train, predict = _mock_prophet_ok(0.40)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            horizon_steps=1,
            artifact_parent=tmp_path,
        )
    assert result.status == "ok"
    for ts in result.paired_timestamps:
        assert ts in {
            prepare_congestion_series(history, asset_id="RD-A-01")["time"]
            .iloc[i]
            .to_pydatetime()
            .astimezone(timezone.utc)
            .isoformat()
            for i in range(len(series))
        }


def test_horizon_five_leakage_prevention(tmp_path: Path) -> None:
    history = _series([0.30 + 0.001 * i for i in range(80)])
    series = prepare_congestion_series(history, asset_id="RD-A-01")
    train, predict = _mock_prophet_ok(0.35)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            horizon_steps=5,
            artifact_parent=tmp_path,
        )
    assert result.horizon_steps == 5
    assert result.candidate_origins == (
        result.paired_sample_count + result.excluded_origin_count
    )
    assert train.calls
    n = len(series)
    holdout = max(5, int(n * 0.20))
    split = n - holdout
    # Reconstruct targets and ensure training end is at least 5 steps earlier.
    call_i = 0
    for i in range(split, n):
        origin_idx = i - 5
        if origin_idx < 0:
            continue
        target = series["time"].iloc[i].to_pydatetime().astimezone(timezone.utc)
        end = train.calls[call_i]["end"]
        if end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)
        else:
            end = end.astimezone(timezone.utc)
        assert end < target
        # Prefix excludes the five observations ending at the target.
        assert train.calls[call_i]["rows"] == origin_idx + 1
        call_i += 1
    assert call_i == len(train.calls)


def test_forecast_shorter_than_requested_horizon(tmp_path: Path) -> None:
    history = _series([0.40] * 40)

    def train(history, *, asset_id, artifact_path=None, **kwargs):
        series = prepare_congestion_series(history, asset_id=asset_id)
        artifact = MagicMock()
        artifact.asset_id = asset_id
        artifact.training_window = {
            "end": series["time"].iloc[-1].to_pydatetime(),
            "rows": len(series),
        }
        return artifact

    def predict_short(artifact, *, horizon, interval=None):
        origin = artifact.training_window["end"]
        if origin.tzinfo is None:
            origin = origin.replace(tzinfo=timezone.utc)
        # Only one point even when horizon requests more.
        points = (
            RoadForecastPoint(
                asset_id=artifact.asset_id,
                timestamp=origin + timedelta(minutes=1),
                horizon="1min",
                predicted_congestion=0.4,
                model_id=MODEL_ID_PROPHET,
            ),
        )
        return RoadBaselineForecast(
            asset_id=artifact.asset_id,
            model_id=MODEL_ID_PROPHET,
            status="ok",
            generated_at=datetime.now(timezone.utc),
            origin_time=origin,
            forecast_horizon="5min",
            forecast_interval="1min",
            points=points,
            source_observation_count=10,
        )

    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict_short),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            horizon_steps=5,
            artifact_parent=tmp_path,
        )
    assert result.paired_sample_count == 0
    assert result.prophet.status == "model_unavailable"
    assert result.prophet.mae is None


def test_forecast_timestamp_mismatch_excluded(tmp_path: Path) -> None:
    history = _series([0.40] * 40)

    def train(history, *, asset_id, artifact_path=None, **kwargs):
        series = prepare_congestion_series(history, asset_id=asset_id)
        artifact = MagicMock()
        artifact.asset_id = asset_id
        artifact.training_window = {
            "end": series["time"].iloc[-1].to_pydatetime(),
            "rows": len(series),
        }
        return artifact

    def predict_skewed(artifact, *, horizon, interval=None):
        origin = artifact.training_window["end"]
        if origin.tzinfo is None:
            origin = origin.replace(tzinfo=timezone.utc)
        steps = max(1, int(round(horizon.total_seconds() / 60.0)))
        # Deliberately offset timestamps by +30s so they never equal targets.
        points = tuple(
            RoadForecastPoint(
                asset_id=artifact.asset_id,
                timestamp=origin + timedelta(minutes=k, seconds=30),
                horizon=f"{k}min",
                predicted_congestion=0.4,
                model_id=MODEL_ID_PROPHET,
            )
            for k in range(1, steps + 1)
        )
        return RoadBaselineForecast(
            asset_id=artifact.asset_id,
            model_id=MODEL_ID_PROPHET,
            status="ok",
            generated_at=datetime.now(timezone.utc),
            origin_time=origin,
            forecast_horizon=f"{steps}min",
            forecast_interval="1min",
            points=points,
            source_observation_count=10,
        )

    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict_skewed),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            horizon_steps=1,
            artifact_parent=tmp_path,
        )
    assert result.paired_sample_count == 0
    assert result.prophet.model_unavailable_count == result.candidate_origins
    assert result.prophet.mae is None


def test_count_reconciliation_invariant(tmp_path: Path) -> None:
    history = _series([0.22] * 45)
    train, predict = _mock_prophet_ok(0.22)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    assert result.candidate_origins == (
        result.paired_sample_count + result.excluded_origin_count
    )


def test_large_horizon_insufficient_origins(tmp_path: Path) -> None:
    history = _series([0.40] * 25)
    train, predict = _mock_prophet_ok(0.40)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train) as train_mock,
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            horizon_steps=60,
            artifact_parent=tmp_path,
        )
    assert result.status == "insufficient_data"
    assert result.candidate_origins == 0
    assert train_mock.call_count == 0


def test_panel_duplicate_asset_ids_deduped(tmp_path: Path) -> None:
    a = _series([0.20] * 40, asset_id="RD-A-01")
    train, predict = _mock_prophet_ok(0.20)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        results = evaluate_panel_three_models(
            a,
            asset_ids=["RD-A-01", "RD-A-01", "RD-A-01"],
            require_readiness=False,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    assert len(results) == 1
    assert results[0].asset_id == "RD-A-01"


def test_panel_empty_with_asset_ids(tmp_path: Path) -> None:
    empty = pd.DataFrame(columns=["time", TARGET_METRIC_KEY, "asset_id"])
    results = evaluate_panel_three_models(
        empty,
        asset_ids=["RD-A-01", "RD-B-01"],
        require_readiness=False,
        artifact_parent=tmp_path,
    )
    assert len(results) == 2
    assert all(r.status == "insufficient_data" for r in results)


def test_panel_missing_readiness_map_entry_blocks(tmp_path: Path) -> None:
    a = _series([0.20] * 40, asset_id="RD-A-01")
    train, predict = _mock_prophet_ok(0.20)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train) as train_mock,
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        results = evaluate_panel_three_models(
            a,
            asset_ids=["RD-A-01"],
            readiness_by_asset={},  # missing entry
            require_readiness=True,
            artifact_parent=tmp_path,
        )
    assert results[0].status == "insufficient_history"
    assert train_mock.call_count == 0


def test_temp_artifacts_cleaned_on_training_failure(tmp_path: Path) -> None:
    history = _series([0.30] * 35, asset_id="RD-D-01")
    written: list[Path] = []

    def boom(history, *, asset_id, artifact_path=None, **kwargs):
        if artifact_path is not None:
            path = Path(artifact_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"partial")
            written.append(path)
        raise RoadProphetError("fit failed")

    with patch("app.ml.road.evaluation.train_road_prophet", side_effect=boom):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-D-01",
            require_readiness=False,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    assert result.prophet.status == "training_failed"
    assert written
    assert all(not p.exists() for p in written)


def test_unpaired_successful_persistence_status(tmp_path: Path) -> None:
    history = _series([0.25] * 30)
    train, predict = _mock_prophet_ok(0.25)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=50,
            artifact_parent=tmp_path,
        )
    assert result.paired_sample_count == 0
    assert result.status == "insufficient_data"
    assert result.persistence.status == "ok"
    assert result.persistence.mae is None
    assert result.moving_average.status == "insufficient_history"


def test_all_models_paired_success(tmp_path: Path) -> None:
    history = _series([0.40] * 40)
    train, predict = _mock_prophet_ok(0.40)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    assert result.status == "ok"
    assert result.paired_sample_count == result.candidate_origins
    assert result.excluded_origin_count == 0
    assert result.persistence.status == "ok"
    assert result.moving_average.status == "ok"
    assert result.prophet.status == "ok"
    assert result.persistence.mae is not None


def test_real_prophet_fixture_requires_successful_result(tmp_path: Path) -> None:
    """Real Prophet walk-forward must produce at least one successful paired result."""
    pytest.importorskip("prophet")
    values = [
        min(1.0, max(0.0, 0.30 + 0.04 * math.sin(i / 10.0) + 0.01 * (i % 5) / 5.0))
        for i in range(60)
    ]
    history = _series(values)
    result = evaluate_three_models_chronological(
        history,
        asset_id="RD-A-01",
        require_readiness=False,
        ma_window=5,
        horizon_steps=1,
        holdout_fraction=0.15,
        min_holdout_points=3,
        min_train_points=10,
        artifact_parent=tmp_path,
    )
    assert result.evaluation_mode == "fixture"
    assert result.status == "ok"
    assert result.paired_sample_count >= 1
    assert result.prophet.status == "ok"
    assert result.prophet.mae is not None
    assert result.persistence.sample_count == result.prophet.sample_count
    assert result.candidate_origins == (
        result.paired_sample_count + result.excluded_origin_count
    )
    for ts in result.paired_timestamps:
        assert "+00:00" in ts or ts.endswith("Z")


def test_to_dict_serializes(tmp_path: Path) -> None:
    history = _series([0.40] * 35)
    train, predict = _mock_prophet_ok(0.40)
    with (
        patch("app.ml.road.evaluation.train_road_prophet", side_effect=train),
        patch("app.ml.road.evaluation.predict_road_prophet", side_effect=predict),
    ):
        result = evaluate_three_models_chronological(
            history,
            asset_id="RD-A-01",
            require_readiness=False,
            ma_window=5,
            artifact_parent=tmp_path,
        )
    payload = result.to_dict()
    assert payload["asset_id"] == "RD-A-01"
    assert "persistence" in payload and "prophet" in payload
    assert isinstance(payload["paired_timestamps"], list)


def test_water_power_gas_untouched_importable() -> None:
    from app.ml.forecasting.dataset import ForecastDatasetBuilder
    from app.ml.gas.forecast_dataset import GasDemandDatasetBuilder
    from app.ml.power.forecast_dataset import PowerLoadDatasetBuilder

    assert ForecastDatasetBuilder is not None
    assert GasDemandDatasetBuilder is not None
    assert PowerLoadDatasetBuilder is not None
