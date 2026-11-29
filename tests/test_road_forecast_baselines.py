"""Phase R5.2 — Road persistence and moving-average congestion baselines."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from app.ml.road.baselines import (
    evaluate_baselines_chronological,
    evaluate_panel_baselines,
    forecast_moving_average,
    forecast_persistence,
    prepare_congestion_series,
)
from app.ml.road.constants import (
    DEFAULT_FORECAST_HORIZON,
    DEFAULT_FORECAST_INTERVAL,
    DEFAULT_MA_WINDOW,
    MODEL_ID_MOVING_AVERAGE,
    MODEL_ID_PERSISTENCE,
    TARGET_METRIC_KEY,
)
from app.ml.road.dataset import RoadAssetDataReadiness


def _series(
    values: list[float],
    *,
    asset_id: str = "RD-A-01",
    start: datetime | None = None,
    freq: str = "1min",
) -> pd.DataFrame:
    start = start or datetime(2026, 11, 3, 10, 0, tzinfo=timezone.utc)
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
        resampled_observation_count=120,
        missing_data_pct=5.0,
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


# ---------------------------------------------------------------------------
# Persistence / MA forecast behaviour
# ---------------------------------------------------------------------------


def test_persistence_produces_constant_future_predictions() -> None:
    history = _series([0.10, 0.20, 0.35])
    fc = forecast_persistence(
        history,
        asset_id="RD-A-01",
        horizon=timedelta(minutes=5),
        interval="1min",
    )
    assert fc.status == "ok"
    assert fc.model_id == MODEL_ID_PERSISTENCE
    assert len(fc.points) == 5
    assert all(abs(p.predicted_congestion - 0.35) < 1e-12 for p in fc.points)
    times = [p.timestamp for p in fc.points]
    assert times == sorted(times)
    assert times[0] > fc.origin_time
    assert all(p.timestamp.tzinfo is not None for p in fc.points)


def test_moving_average_expected_value() -> None:
    values = [0.10, 0.20, 0.30, 0.40]
    history = _series(values)
    fc = forecast_moving_average(
        history,
        asset_id="RD-A-01",
        window=4,
        horizon=timedelta(minutes=3),
        interval="1min",
    )
    assert fc.status == "ok"
    expected = sum(values) / 4.0
    assert all(abs(p.predicted_congestion - expected) < 1e-12 for p in fc.points)
    assert len(fc.points) == 3


def test_moving_average_insufficient_window() -> None:
    history = _series([0.1, 0.2, 0.3])
    fc = forecast_moving_average(history, asset_id="RD-A-01", window=12)
    assert fc.status == "insufficient_history"
    assert fc.points == ()
    assert "Need at least 12" in (fc.explanation or "")


def test_assets_never_share_observations() -> None:
    a = _series([0.1, 0.2, 0.9], asset_id="RD-A-01")
    b = _series([0.4, 0.5, 0.15], asset_id="RD-B-01")
    panel = pd.concat([a, b], ignore_index=True)
    fc_a = forecast_persistence(panel, asset_id="RD-A-01", horizon=timedelta(minutes=1))
    fc_b = forecast_persistence(panel, asset_id="RD-B-01", horizon=timedelta(minutes=1))
    assert fc_a.points[0].predicted_congestion == pytest.approx(0.9)
    assert fc_b.points[0].predicted_congestion == pytest.approx(0.15)
    assert fc_a.points[0].asset_id == "RD-A-01"
    assert fc_b.points[0].asset_id == "RD-B-01"


def test_utc_timestamp_normalization() -> None:
    naive = datetime(2026, 11, 3, 10, 0, 0)  # naive
    frame = pd.DataFrame(
        {
            "time": [naive, naive + timedelta(minutes=1)],
            TARGET_METRIC_KEY: [0.2, 0.3],
            "asset_id": ["RD-A-01", "RD-A-01"],
        }
    )
    series = prepare_congestion_series(frame, asset_id="RD-A-01")
    assert str(series["time"].dt.tz) == "UTC"
    fc = forecast_persistence(series, asset_id="RD-A-01", horizon=timedelta(minutes=1))
    assert fc.origin_time is not None
    assert fc.origin_time.tzinfo is not None
    assert fc.points[0].timestamp.tzinfo is not None


def test_invalid_and_non_finite_values_rejected() -> None:
    frame = pd.DataFrame(
        {
            "time": pd.date_range(
                "2026-11-03", periods=5, freq="1min", tz="UTC"
            ),
            TARGET_METRIC_KEY: [0.2, math.nan, math.inf, -0.1, 1.5],
            "asset_id": ["RD-A-01"] * 5,
        }
    )
    series = prepare_congestion_series(frame, asset_id="RD-A-01")
    assert len(series) == 1
    assert float(series.iloc[0][TARGET_METRIC_KEY]) == pytest.approx(0.2)


def test_predictions_clamped_to_unit_interval() -> None:
    # Persistence level comes from cleaned history already in range; clamp path
    # exercised via moving average of valid values still in [0,1].
    history = _series([0.0, 1.0, 0.5, 0.25])
    fc = forecast_moving_average(
        history, asset_id="RD-A-01", window=4, horizon=timedelta(minutes=1)
    )
    assert 0.0 <= fc.points[0].predicted_congestion <= 1.0


def test_persistence_empty_history() -> None:
    fc = forecast_persistence(
        pd.DataFrame(columns=["time", TARGET_METRIC_KEY, "asset_id"]),
        asset_id="RD-A-01",
    )
    assert fc.status == "insufficient_history"
    assert fc.points == ()


def test_no_future_observation_leakage_in_moving_average() -> None:
    """MA at origin must ignore values after the series end (fixture check)."""
    history = _series([0.10, 0.20, 0.30, 0.90])
    # Forecast using only first three points.
    truncated = history.iloc[:3]
    fc = forecast_moving_average(
        truncated, asset_id="RD-A-01", window=3, horizon=timedelta(minutes=1)
    )
    assert fc.points[0].predicted_congestion == pytest.approx(0.20)
    # Full series MA ending at 0.90 would differ.
    full = forecast_moving_average(
        history, asset_id="RD-A-01", window=3, horizon=timedelta(minutes=1)
    )
    assert full.points[0].predicted_congestion == pytest.approx((0.20 + 0.30 + 0.90) / 3)


# ---------------------------------------------------------------------------
# Chronological evaluation
# ---------------------------------------------------------------------------


def test_chronological_evaluation_metrics_known_fixture() -> None:
    # Constant series → persistence and MA should have MAE/RMSE ~ 0.
    values = [0.40] * 40
    history = _series(values)
    result = evaluate_baselines_chronological(
        history,
        asset_id="RD-A-01",
        readiness=_ready(),
        require_readiness=True,
        ma_window=5,
        horizon_steps=1,
    )
    assert result.status == "ok"
    assert result.persistence.sample_count == result.moving_average.sample_count
    assert result.persistence.holdout_timestamps == result.moving_average.holdout_timestamps
    assert result.persistence.mae == pytest.approx(0.0, abs=1e-9)
    assert result.persistence.rmse == pytest.approx(0.0, abs=1e-9)
    assert result.moving_average.mae == pytest.approx(0.0, abs=1e-9)


def test_mae_rmse_manual_persistence_fixture() -> None:
    # Construct series where last train value predicts holdout with known errors.
    # Use require_readiness=False and enough points; walk-forward one-step.
    values = [0.1] * 20 + [0.5, 0.6, 0.7, 0.8, 0.9]
    history = _series(values)
    result = evaluate_baselines_chronological(
        history,
        asset_id="RD-A-01",
        require_readiness=False,
        ma_window=3,
        horizon_steps=1,
        holdout_fraction=0.2,
        min_holdout_points=5,
        min_train_points=10,
    )
    assert result.status == "ok"
    assert result.persistence.sample_count >= 5
    # Recompute persistence walk-forward MAE for the same rule.
    series = prepare_congestion_series(history, asset_id="RD-A-01")
    n = len(series)
    holdout = max(5, int(n * 0.2))
    split = n - holdout
    y_true = []
    y_hat = []
    for i in range(split, n):
        origin_idx = i - 1
        if origin_idx < 2:  # MA window 3 alignment in evaluator skips these for both
            continue
        # Match evaluator: skip if hist length < ma_window
        hist_len = origin_idx + 1
        if hist_len < 3:
            continue
        y_true.append(float(series[TARGET_METRIC_KEY].iloc[i]))
        y_hat.append(float(series[TARGET_METRIC_KEY].iloc[origin_idx]))
    err = np.asarray(y_hat) - np.asarray(y_true)
    expected_mae = float(np.mean(np.abs(err)))
    expected_rmse = float(np.sqrt(np.mean(err**2)))
    assert result.persistence.mae == pytest.approx(round(expected_mae, 6))
    assert result.persistence.rmse == pytest.approx(round(expected_rmse, 6))


def test_both_baselines_share_identical_holdout_timestamps() -> None:
    history = _series([0.1 + 0.01 * i for i in range(50)])
    result = evaluate_baselines_chronological(
        history,
        asset_id="RD-C-01",
        require_readiness=False,
        ma_window=5,
    )
    assert result.persistence.holdout_timestamps == result.moving_average.holdout_timestamps
    assert len(result.holdout_timestamps) == result.persistence.sample_count


def test_readiness_failure_blocks_evaluation() -> None:
    history = _series([0.2] * 50)
    result = evaluate_baselines_chronological(
        history,
        asset_id="RD-A-01",
        readiness=_unready("RD-A-01"),
        require_readiness=True,
    )
    assert result.status == "insufficient_history"
    assert result.persistence.mae is None
    assert result.moving_average.mae is None
    assert "R5.1 readiness failure" in (result.explanation or "")


def test_missing_readiness_blocks_when_required() -> None:
    history = _series([0.2] * 50)
    result = evaluate_baselines_chronological(
        history,
        asset_id="RD-A-01",
        readiness=None,
        require_readiness=True,
    )
    assert result.status == "insufficient_history"
    assert "required" in (result.explanation or "").lower()


def test_insufficient_data_explicit_status() -> None:
    history = _series([0.2, 0.3, 0.4])
    result = evaluate_baselines_chronological(
        history,
        asset_id="RD-A-01",
        require_readiness=False,
    )
    assert result.status == "insufficient_data"
    assert result.persistence.sample_count == 0


def test_multiple_segments_evaluated_independently() -> None:
    a = _series([0.2] * 40, asset_id="RD-A-01")
    b = _series([0.8] * 40, asset_id="RD-B-01")
    panel = pd.concat([a, b], ignore_index=True)
    results = evaluate_panel_baselines(
        panel,
        require_readiness=False,
        ma_window=5,
    )
    assert {r.asset_id for r in results} == {"RD-A-01", "RD-B-01"}
    assert all(r.status == "ok" for r in results)
    # Constant per asset → near-zero errors, different levels don't mix.
    for r in results:
        assert r.persistence.mae == pytest.approx(0.0, abs=1e-9)


def test_failed_assets_not_silently_skipped() -> None:
    a = _series([0.2] * 40, asset_id="RD-A-01")
    results = evaluate_panel_baselines(
        a,
        asset_ids=["RD-A-01", "RD-D-01"],
        readiness_by_asset={
            "RD-A-01": _ready("RD-A-01"),
            "RD-D-01": _unready("RD-D-01"),
        },
        require_readiness=True,
    )
    assert len(results) == 2
    by_id = {r.asset_id: r for r in results}
    assert by_id["RD-A-01"].status == "ok"
    assert by_id["RD-D-01"].status == "insufficient_history"


def test_default_horizon_and_interval_documented() -> None:
    assert DEFAULT_FORECAST_HORIZON == timedelta(hours=1)
    assert DEFAULT_FORECAST_INTERVAL == "1min"
    assert DEFAULT_MA_WINDOW == 12


def test_forecast_points_ordered_and_model_ids() -> None:
    history = _series([0.11, 0.22, 0.33, 0.44] * 3)
    p = forecast_persistence(history, asset_id="RD-A-01")
    m = forecast_moving_average(history, asset_id="RD-A-01", window=4)
    assert p.status == "ok" and m.status == "ok"
    assert [x.timestamp for x in p.points] == sorted(x.timestamp for x in p.points)
    assert all(x.model_id == MODEL_ID_PERSISTENCE for x in p.points)
    assert all(x.model_id == MODEL_ID_MOVING_AVERAGE for x in m.points)


def test_water_power_gas_forecast_modules_untouched_importable() -> None:
    from app.ml.forecasting.dataset import ForecastDatasetBuilder
    from app.ml.gas.forecast_dataset import GasDemandDatasetBuilder
    from app.ml.power.forecast_dataset import PowerLoadDatasetBuilder

    assert ForecastDatasetBuilder is not None
    assert GasDemandDatasetBuilder is not None
    assert PowerLoadDatasetBuilder is not None
