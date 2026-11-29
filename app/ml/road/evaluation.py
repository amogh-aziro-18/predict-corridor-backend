"""Road three-model chronological forecast evaluation — Phase R5.4.

POC ASSUMPTION — NOT TRAFFIC-ENGINEERING / FORECAST-ACCURACY STANDARD.

Compares Persistence, Moving Average, and Prophet on identical chronological
origins and target timestamps. Metrics are computed only on the paired set
where all three models succeed. Does not modify baseline or Prophet math.
"""

from __future__ import annotations

import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from app.ml.road.baselines import (
    forecast_moving_average,
    forecast_persistence,
    prepare_congestion_series,
)
from app.ml.road.constants import (
    DEFAULT_FORECAST_INTERVAL,
    DEFAULT_MA_WINDOW,
    HOLDOUT_FRACTION,
    MIN_HOLDOUT_POINTS,
    MIN_TRAIN_POINTS_FOR_EVAL,
    MIN_TRAINING_POINTS_PROPHET,
    MODEL_ID_MOVING_AVERAGE,
    MODEL_ID_PERSISTENCE,
    MODEL_ID_PROPHET,
    TARGET_METRIC_KEY,
)
from app.ml.road.dataset import RoadAssetDataReadiness
from app.ml.road.prophet_model import (
    RoadProphetError,
    RoadProphetInsufficientHistoryError,
    predict_road_prophet,
    train_road_prophet,
)

# Primary + optional horizons (steps at DEFAULT_FORECAST_INTERVAL).
PRIMARY_HORIZON_STEPS = 1
OPTIONAL_HORIZON_STEPS: tuple[int, ...] = (5, 15, 60)

_STATUS_OK = "ok"
_STATUS_INSUFFICIENT_HISTORY = "insufficient_history"
_STATUS_INSUFFICIENT_DATA = "insufficient_data"
_STATUS_MODEL_UNAVAILABLE = "model_unavailable"
_STATUS_TRAINING_FAILED = "training_failed"


@dataclass(frozen=True)
class RoadModelEvalResult:
    """Per-model metrics for one asset / horizon (paired samples only)."""

    model_id: str
    status: str
    mae: float | None
    rmse: float | None
    sample_count: int
    insufficient_history_count: int = 0
    model_unavailable_count: int = 0
    training_failed_count: int = 0
    explanation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RoadThreeModelComparison:
    """
    Fair three-model chronological comparison for one road_segment.

    Comparative MAE/RMSE are defined only on ``paired_timestamps`` where all
    three models returned ``ok`` predictions for the same target.
    """

    asset_id: str
    status: str
    horizon_steps: int
    forecast_interval: str
    candidate_origins: int
    paired_sample_count: int
    excluded_origin_count: int
    paired_timestamps: tuple[str, ...]
    persistence: RoadModelEvalResult
    moving_average: RoadModelEvalResult
    prophet: RoadModelEvalResult
    train_rows: int = 0
    holdout_rows: int = 0
    evaluation_mode: str = "live"  # live | fixture
    explanation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "status": self.status,
            "horizon_steps": self.horizon_steps,
            "forecast_interval": self.forecast_interval,
            "candidate_origins": self.candidate_origins,
            "paired_sample_count": self.paired_sample_count,
            "excluded_origin_count": self.excluded_origin_count,
            "paired_timestamps": list(self.paired_timestamps),
            "persistence": self.persistence.to_dict(),
            "moving_average": self.moving_average.to_dict(),
            "prophet": self.prophet.to_dict(),
            "train_rows": self.train_rows,
            "holdout_rows": self.holdout_rows,
            "evaluation_mode": self.evaluation_mode,
            "explanation": self.explanation,
        }


@dataclass
class _OriginAttempt:
    """Internal per-origin bookkeeping (not part of the public API)."""

    target_index: int
    target_timestamp: str
    actual: float
    persistence_status: str
    persistence_hat: float | None
    ma_status: str
    ma_hat: float | None
    prophet_status: str
    prophet_hat: float | None
    prophet_train_end: datetime | None = None
    prophet_train_rows: int = 0


def evaluate_three_models_chronological(
    history: pd.DataFrame,
    *,
    asset_id: str,
    readiness: RoadAssetDataReadiness | None = None,
    require_readiness: bool = True,
    ma_window: int = DEFAULT_MA_WINDOW,
    horizon_steps: int = PRIMARY_HORIZON_STEPS,
    forecast_interval: str = DEFAULT_FORECAST_INTERVAL,
    holdout_fraction: float = HOLDOUT_FRACTION,
    min_holdout_points: int = MIN_HOLDOUT_POINTS,
    min_train_points: int = MIN_TRAIN_POINTS_FOR_EVAL,
    min_prophet_points: int = MIN_TRAINING_POINTS_PROPHET,
    artifact_parent: Path | None = None,
) -> RoadThreeModelComparison:
    """
    Walk-forward comparison of Persistence, Moving Average, and Prophet.

    Methodology
    -----------
    1. Prepare a chronological per-asset congestion series (no shuffle).
    2. When ``require_readiness=True``, enforce the outer R5.1 readiness gate
       before any training or metric calculation (live evaluation path).
    3. Split chronologically into a training prefix and holdout region.
    4. For each holdout target index ``i`` with ``origin_idx = i - horizon_steps``:
       use only ``series.iloc[: origin_idx + 1]`` as history for all models.
    5. Retrain Prophet on that prefix into a temporary artifact directory —
       never into the production artifact store, and never using a full-series
       artifact. Target observation at ``i`` is excluded from the prefix.
    6. Score MAE/RMSE only on origins where all three models return ``ok``.

    Fixture evaluation may set ``require_readiness=False`` explicitly.
    """
    series = prepare_congestion_series(history, asset_id=asset_id)
    horizon_steps = max(1, int(horizon_steps))
    ma_window = int(ma_window)
    min_prophet_points = max(1, int(min_prophet_points))
    evaluation_mode = "live" if require_readiness else "fixture"

    if require_readiness:
        if readiness is None:
            return _blocked_comparison(
                asset_id,
                horizon_steps=horizon_steps,
                forecast_interval=forecast_interval,
                evaluation_mode=evaluation_mode,
                explanation=(
                    "R5.1 readiness report is required for live evaluation "
                    "(require_readiness=True) but was not provided."
                ),
                status=_STATUS_INSUFFICIENT_HISTORY,
            )
        if readiness.asset_id != str(asset_id):
            return _blocked_comparison(
                asset_id,
                horizon_steps=horizon_steps,
                forecast_interval=forecast_interval,
                evaluation_mode=evaluation_mode,
                explanation=(
                    f"R5.1 readiness asset_id {readiness.asset_id!r} does not match "
                    f"requested asset_id {str(asset_id)!r}."
                ),
                status=_STATUS_INSUFFICIENT_HISTORY,
            )
        if not readiness.sufficient_history:
            detail = readiness.explanation or "Asset failed R5.1 readiness gate."
            return _blocked_comparison(
                asset_id,
                horizon_steps=horizon_steps,
                forecast_interval=forecast_interval,
                evaluation_mode=evaluation_mode,
                explanation=(
                    "R5.1 readiness failure prevents three-model evaluation. "
                    f"{detail}"
                ),
                status=_STATUS_INSUFFICIENT_HISTORY,
            )

    n = len(series)
    if n < min_train_points + min_holdout_points:
        return _blocked_comparison(
            asset_id,
            horizon_steps=horizon_steps,
            forecast_interval=forecast_interval,
            evaluation_mode=evaluation_mode,
            explanation=(
                f"Insufficient data for chronological evaluation: {n} valid points "
                f"(need at least {min_train_points + min_holdout_points})."
            ),
            status=_STATUS_INSUFFICIENT_DATA,
        )

    holdout = max(min_holdout_points, int(n * holdout_fraction))
    split = n - holdout
    if split < min_train_points:
        return _blocked_comparison(
            asset_id,
            horizon_steps=horizon_steps,
            forecast_interval=forecast_interval,
            evaluation_mode=evaluation_mode,
            explanation=(
                f"Insufficient train split for chronological evaluation: "
                f"train={split}, holdout={holdout}."
            ),
            status=_STATUS_INSUFFICIENT_DATA,
        )

    candidate_indices: list[int] = []
    for i in range(split, n):
        origin_idx = i - horizon_steps
        if origin_idx < 0:
            continue
        candidate_indices.append(i)

    if not candidate_indices:
        return _blocked_comparison(
            asset_id,
            horizon_steps=horizon_steps,
            forecast_interval=forecast_interval,
            evaluation_mode=evaluation_mode,
            explanation="No holdout timestamps remain after horizon alignment.",
            status=_STATUS_INSUFFICIENT_DATA,
            train_rows=split,
            holdout_rows=holdout,
        )

    horizon_td = _steps_to_timedelta(horizon_steps, forecast_interval)
    attempts: list[_OriginAttempt] = []

    with tempfile.TemporaryDirectory(
        prefix="road_r54_eval_",
        dir=str(artifact_parent) if artifact_parent is not None else None,
    ) as tmp:
        tmp_root = Path(tmp)
        for i in candidate_indices:
            origin_idx = i - horizon_steps
            hist = series.iloc[: origin_idx + 1].copy()
            target_time = series["time"].iloc[i]
            actual = float(series[TARGET_METRIC_KEY].iloc[i])
            target_ts = _as_utc(target_time.to_pydatetime()).isoformat()

            target_dt = _as_utc(target_time.to_pydatetime())
            p_status, p_hat = _predict_baseline(
                forecast_persistence,
                hist,
                asset_id=asset_id,
                horizon=horizon_td,
                interval=forecast_interval,
                horizon_steps=horizon_steps,
                target_time=target_dt,
            )
            m_status, m_hat = _predict_baseline(
                forecast_moving_average,
                hist,
                asset_id=asset_id,
                horizon=horizon_td,
                interval=forecast_interval,
                horizon_steps=horizon_steps,
                target_time=target_dt,
                window=ma_window,
            )
            pr_status, pr_hat, train_end, train_rows = _predict_prophet_origin(
                hist,
                asset_id=asset_id,
                horizon=horizon_td,
                interval=forecast_interval,
                horizon_steps=horizon_steps,
                min_prophet_points=min_prophet_points,
                artifact_dir=tmp_root,
                origin_idx=origin_idx,
                target_time=target_dt,
            )

            attempts.append(
                _OriginAttempt(
                    target_index=i,
                    target_timestamp=target_ts,
                    actual=actual,
                    persistence_status=p_status,
                    persistence_hat=p_hat,
                    ma_status=m_status,
                    ma_hat=m_hat,
                    prophet_status=pr_status,
                    prophet_hat=pr_hat,
                    prophet_train_end=train_end,
                    prophet_train_rows=train_rows,
                )
            )

    return _assemble_comparison(
        asset_id=str(asset_id),
        horizon_steps=horizon_steps,
        forecast_interval=forecast_interval,
        evaluation_mode=evaluation_mode,
        train_rows=split,
        holdout_rows=holdout,
        attempts=attempts,
    )


def evaluate_three_models_multi_horizon(
    history: pd.DataFrame,
    *,
    asset_id: str,
    readiness: RoadAssetDataReadiness | None = None,
    require_readiness: bool = True,
    horizons: Sequence[int] | None = None,
    ma_window: int = DEFAULT_MA_WINDOW,
    forecast_interval: str = DEFAULT_FORECAST_INTERVAL,
    holdout_fraction: float = HOLDOUT_FRACTION,
    min_holdout_points: int = MIN_HOLDOUT_POINTS,
    min_train_points: int = MIN_TRAIN_POINTS_FOR_EVAL,
    artifact_parent: Path | None = None,
) -> list[RoadThreeModelComparison]:
    """
    Evaluate supported horizons independently.

    Default horizons: primary 1-step, then optional 5 / 15 / 60. Horizons that
    cannot form candidates still return an explicit ``insufficient_data``
    result — they are not silently omitted.
    """
    requested = list(horizons) if horizons is not None else [
        PRIMARY_HORIZON_STEPS,
        *OPTIONAL_HORIZON_STEPS,
    ]
    # Deduplicate while preserving order.
    seen: set[int] = set()
    ordered: list[int] = []
    for h in requested:
        h_int = max(1, int(h))
        if h_int not in seen:
            seen.add(h_int)
            ordered.append(h_int)

    results: list[RoadThreeModelComparison] = []
    for h in ordered:
        results.append(
            evaluate_three_models_chronological(
                history,
                asset_id=asset_id,
                readiness=readiness,
                require_readiness=require_readiness,
                ma_window=ma_window,
                horizon_steps=h,
                forecast_interval=forecast_interval,
                holdout_fraction=holdout_fraction,
                min_holdout_points=min_holdout_points,
                min_train_points=min_train_points,
                artifact_parent=artifact_parent,
            )
        )
    return results


def evaluate_panel_three_models(
    panel: pd.DataFrame,
    *,
    readiness_by_asset: dict[str, RoadAssetDataReadiness] | None = None,
    require_readiness: bool = True,
    asset_ids: Sequence[str] | None = None,
    ma_window: int = DEFAULT_MA_WINDOW,
    horizon_steps: int = PRIMARY_HORIZON_STEPS,
    forecast_interval: str = DEFAULT_FORECAST_INTERVAL,
    artifact_parent: Path | None = None,
) -> list[RoadThreeModelComparison]:
    """Evaluate each road segment independently (assets never mixed)."""
    evaluation_mode = "live" if require_readiness else "fixture"

    if panel is None or panel.empty:
        ids = list(asset_ids or [])
        if not ids and readiness_by_asset:
            ids = list(readiness_by_asset.keys())
        return [
            _blocked_comparison(
                aid,
                horizon_steps=horizon_steps,
                forecast_interval=forecast_interval,
                evaluation_mode=evaluation_mode,
                explanation="Empty congestion panel.",
                status=_STATUS_INSUFFICIENT_DATA,
            )
            for aid in ids
        ]

    if asset_ids is None:
        if "asset_id" not in panel.columns:
            raise ValueError("Panel must include asset_id for multi-asset evaluation")
        asset_ids = sorted({str(a) for a in panel["asset_id"].tolist()})

    # Deduplicate while preserving caller order (avoid silent double evaluation).
    seen: set[str] = set()
    ordered_ids: list[str] = []
    for aid in asset_ids:
        key = str(aid)
        if key not in seen:
            seen.add(key)
            ordered_ids.append(key)

    results: list[RoadThreeModelComparison] = []
    for aid in ordered_ids:
        readiness = None
        if readiness_by_asset is not None:
            readiness = readiness_by_asset.get(str(aid))
        results.append(
            evaluate_three_models_chronological(
                panel,
                asset_id=str(aid),
                readiness=readiness,
                require_readiness=require_readiness,
                ma_window=ma_window,
                horizon_steps=horizon_steps,
                forecast_interval=forecast_interval,
                artifact_parent=artifact_parent,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Origin predictors
# ---------------------------------------------------------------------------


def _predict_baseline(
    forecast_fn,
    hist: pd.DataFrame,
    *,
    asset_id: str,
    horizon,
    interval: str,
    horizon_steps: int,
    target_time: datetime,
    window: int | None = None,
) -> tuple[str, float | None]:
    kwargs: dict[str, Any] = {
        "asset_id": asset_id,
        "horizon": horizon,
        "interval": interval,
    }
    if window is not None:
        kwargs["window"] = window

    try:
        fc = forecast_fn(hist, **kwargs)
    except Exception:  # noqa: BLE001 — surface as unavailable, do not invent
        return _STATUS_MODEL_UNAVAILABLE, None

    if fc.status == _STATUS_INSUFFICIENT_HISTORY:
        return _STATUS_INSUFFICIENT_HISTORY, None
    if fc.status != _STATUS_OK or not fc.points:
        return _STATUS_MODEL_UNAVAILABLE, None

    return _extract_horizon_prediction(fc.points, horizon_steps, target_time)


def _predict_prophet_origin(
    hist: pd.DataFrame,
    *,
    asset_id: str,
    horizon,
    interval: str,
    horizon_steps: int,
    min_prophet_points: int,
    artifact_dir: Path,
    origin_idx: int,
    target_time: datetime,
) -> tuple[str, float | None, datetime | None, int]:
    """
    Train Prophet on the origin prefix only; predict the required horizon.

    Outer readiness is assumed already enforced by the caller when required.
    Inner training uses ``require_readiness=False`` but still enforces
    ``min_prophet_points``. Temporary artifacts stay under ``artifact_dir``.
    """
    series = prepare_congestion_series(hist, asset_id=asset_id)
    if len(series) < min_prophet_points:
        return _STATUS_INSUFFICIENT_HISTORY, None, None, int(len(series))

    # Leakage guard: training end must be strictly before the target timestamp.
    train_end = _as_utc(series["time"].iloc[-1].to_pydatetime())
    if train_end >= target_time:
        return _STATUS_MODEL_UNAVAILABLE, None, train_end, int(len(series))

    artifact_path = (
        artifact_dir / f"prophet_road_congestion_{asset_id}_origin{origin_idx}.pkl"
    )
    try:
        artifact = train_road_prophet(
            series,
            asset_id=asset_id,
            readiness=None,
            require_readiness=False,
            resample_freq=interval,
            artifact_path=artifact_path,
        )
        fc = predict_road_prophet(artifact, horizon=horizon, interval=interval)
    except RoadProphetInsufficientHistoryError:
        return _STATUS_INSUFFICIENT_HISTORY, None, train_end, int(len(series))
    except RoadProphetError:
        return _STATUS_TRAINING_FAILED, None, train_end, int(len(series))
    except Exception:  # noqa: BLE001
        return _STATUS_TRAINING_FAILED, None, train_end, int(len(series))

    if fc.status != _STATUS_OK or not fc.points:
        return _STATUS_MODEL_UNAVAILABLE, None, train_end, int(len(series))

    status, hat = _extract_horizon_prediction(fc.points, horizon_steps, target_time)
    return status, hat, train_end, int(len(series))


def _extract_horizon_prediction(
    points: Sequence[Any],
    horizon_steps: int,
    target_time: datetime,
) -> tuple[str, float | None]:
    """
    Require exactly the requested horizon index and matching target timestamp.

    Never substitutes a shorter-horizon point when the forecast is incomplete.
    """
    if len(points) < horizon_steps:
        return _STATUS_MODEL_UNAVAILABLE, None
    point = points[horizon_steps - 1]
    point_ts = _as_utc(point.timestamp)
    target_ts = _as_utc(target_time)
    if point_ts != target_ts:
        return _STATUS_MODEL_UNAVAILABLE, None
    return _STATUS_OK, float(point.predicted_congestion)


# ---------------------------------------------------------------------------
# Assembly / metrics
# ---------------------------------------------------------------------------


def _assemble_comparison(
    *,
    asset_id: str,
    horizon_steps: int,
    forecast_interval: str,
    evaluation_mode: str,
    train_rows: int,
    holdout_rows: int,
    attempts: list[_OriginAttempt],
) -> RoadThreeModelComparison:
    candidate_origins = len(attempts)

    fail_counts = {
        MODEL_ID_PERSISTENCE: _empty_fail_counts(),
        MODEL_ID_MOVING_AVERAGE: _empty_fail_counts(),
        MODEL_ID_PROPHET: _empty_fail_counts(),
    }
    for attempt in attempts:
        _tally(fail_counts[MODEL_ID_PERSISTENCE], attempt.persistence_status)
        _tally(fail_counts[MODEL_ID_MOVING_AVERAGE], attempt.ma_status)
        _tally(fail_counts[MODEL_ID_PROPHET], attempt.prophet_status)

    paired = [
        a
        for a in attempts
        if a.persistence_status == _STATUS_OK
        and a.ma_status == _STATUS_OK
        and a.prophet_status == _STATUS_OK
        and a.persistence_hat is not None
        and a.ma_hat is not None
        and a.prophet_hat is not None
    ]
    excluded = candidate_origins - len(paired)
    assert candidate_origins == len(paired) + excluded
    paired_ts = tuple(a.target_timestamp for a in paired)

    persist_successes = sum(
        1 for a in attempts if a.persistence_status == _STATUS_OK
    )
    ma_successes = sum(1 for a in attempts if a.ma_status == _STATUS_OK)
    prophet_successes = sum(1 for a in attempts if a.prophet_status == _STATUS_OK)

    if not paired:
        explanation = (
            "No paired origins where Persistence, Moving Average, and Prophet "
            f"all succeeded (candidates={candidate_origins}, excluded={excluded})."
        )
        return RoadThreeModelComparison(
            asset_id=asset_id,
            status=_STATUS_INSUFFICIENT_DATA,
            horizon_steps=horizon_steps,
            forecast_interval=forecast_interval,
            candidate_origins=candidate_origins,
            paired_sample_count=0,
            excluded_origin_count=excluded,
            paired_timestamps=(),
            persistence=_unpaired_or_failed_model_result(
                MODEL_ID_PERSISTENCE,
                fail_counts[MODEL_ID_PERSISTENCE],
                success_count=persist_successes,
            ),
            moving_average=_unpaired_or_failed_model_result(
                MODEL_ID_MOVING_AVERAGE,
                fail_counts[MODEL_ID_MOVING_AVERAGE],
                success_count=ma_successes,
            ),
            prophet=_unpaired_or_failed_model_result(
                MODEL_ID_PROPHET,
                fail_counts[MODEL_ID_PROPHET],
                success_count=prophet_successes,
            ),
            train_rows=train_rows,
            holdout_rows=holdout_rows,
            evaluation_mode=evaluation_mode,
            explanation=explanation,
        )

    y_true = np.asarray([a.actual for a in paired], dtype=float)
    y_p = np.asarray([a.persistence_hat for a in paired], dtype=float)
    y_m = np.asarray([a.ma_hat for a in paired], dtype=float)
    y_pr = np.asarray([a.prophet_hat for a in paired], dtype=float)
    n_paired = len(paired)

    return RoadThreeModelComparison(
        asset_id=asset_id,
        status=_STATUS_OK,
        horizon_steps=horizon_steps,
        forecast_interval=forecast_interval,
        candidate_origins=candidate_origins,
        paired_sample_count=n_paired,
        excluded_origin_count=excluded,
        paired_timestamps=paired_ts,
        persistence=_ok_model_result(
            MODEL_ID_PERSISTENCE, y_true, y_p, fail_counts[MODEL_ID_PERSISTENCE]
        ),
        moving_average=_ok_model_result(
            MODEL_ID_MOVING_AVERAGE, y_true, y_m, fail_counts[MODEL_ID_MOVING_AVERAGE]
        ),
        prophet=_ok_model_result(
            MODEL_ID_PROPHET, y_true, y_pr, fail_counts[MODEL_ID_PROPHET]
        ),
        train_rows=train_rows,
        holdout_rows=holdout_rows,
        evaluation_mode=evaluation_mode,
        explanation=(
            "POC chronological walk-forward on paired origins only; "
            "not real-world traffic accuracy."
        ),
    )


def _empty_fail_counts() -> dict[str, int]:
    return {
        _STATUS_INSUFFICIENT_HISTORY: 0,
        _STATUS_MODEL_UNAVAILABLE: 0,
        _STATUS_TRAINING_FAILED: 0,
    }


def _tally(counts: dict[str, int], status: str) -> None:
    if status == _STATUS_OK:
        return
    if status in counts:
        counts[status] += 1
    else:
        # Treat unexpected statuses as model_unavailable for auditable counts.
        counts[_STATUS_MODEL_UNAVAILABLE] += 1


def _ok_model_result(
    model_id: str,
    y_true: np.ndarray,
    y_hat: np.ndarray,
    fail_counts: dict[str, int],
) -> RoadModelEvalResult:
    metrics = _forecast_metrics(y_true, y_hat)
    return RoadModelEvalResult(
        model_id=model_id,
        status=_STATUS_OK,
        mae=metrics["mae"],
        rmse=metrics["rmse"],
        sample_count=int(len(y_true)),
        insufficient_history_count=fail_counts[_STATUS_INSUFFICIENT_HISTORY],
        model_unavailable_count=fail_counts[_STATUS_MODEL_UNAVAILABLE],
        training_failed_count=fail_counts[_STATUS_TRAINING_FAILED],
        explanation="paired chronological holdout",
    )


def _unpaired_or_failed_model_result(
    model_id: str,
    fail_counts: dict[str, int],
    *,
    success_count: int,
) -> RoadModelEvalResult:
    """
    Distinguish model execution success from comparative-metric availability.

    If the model produced at least one successful origin prediction but the
    three-model paired set is empty, status remains ``ok`` with ``mae``/``rmse``
    left ``None``. Genuine all-failure models keep their failure status.
    """
    if success_count > 0:
        return RoadModelEvalResult(
            model_id=model_id,
            status=_STATUS_OK,
            mae=None,
            rmse=None,
            sample_count=0,
            insufficient_history_count=fail_counts[_STATUS_INSUFFICIENT_HISTORY],
            model_unavailable_count=fail_counts[_STATUS_MODEL_UNAVAILABLE],
            training_failed_count=fail_counts[_STATUS_TRAINING_FAILED],
            explanation=(
                "Model execution succeeded on one or more origins, but comparative "
                "MAE/RMSE are unavailable because no common successful prediction "
                "set exists across Persistence, Moving Average, and Prophet."
            ),
        )

    if fail_counts[_STATUS_TRAINING_FAILED] > 0:
        status = _STATUS_TRAINING_FAILED
    elif fail_counts[_STATUS_INSUFFICIENT_HISTORY] > 0:
        status = _STATUS_INSUFFICIENT_HISTORY
    elif fail_counts[_STATUS_MODEL_UNAVAILABLE] > 0:
        status = _STATUS_MODEL_UNAVAILABLE
    else:
        status = _STATUS_INSUFFICIENT_DATA
    return RoadModelEvalResult(
        model_id=model_id,
        status=status,
        mae=None,
        rmse=None,
        sample_count=0,
        insufficient_history_count=fail_counts[_STATUS_INSUFFICIENT_HISTORY],
        model_unavailable_count=fail_counts[_STATUS_MODEL_UNAVAILABLE],
        training_failed_count=fail_counts[_STATUS_TRAINING_FAILED],
        explanation="no successful origin predictions for this model",
    )


def _blocked_comparison(
    asset_id: str,
    *,
    horizon_steps: int,
    forecast_interval: str,
    evaluation_mode: str,
    explanation: str,
    status: str,
    train_rows: int = 0,
    holdout_rows: int = 0,
) -> RoadThreeModelComparison:
    empty = RoadModelEvalResult(
        model_id=MODEL_ID_PERSISTENCE,
        status=status,
        mae=None,
        rmse=None,
        sample_count=0,
        explanation=explanation,
    )
    empty_ma = RoadModelEvalResult(
        model_id=MODEL_ID_MOVING_AVERAGE,
        status=status,
        mae=None,
        rmse=None,
        sample_count=0,
        explanation=explanation,
    )
    empty_pr = RoadModelEvalResult(
        model_id=MODEL_ID_PROPHET,
        status=status,
        mae=None,
        rmse=None,
        sample_count=0,
        explanation=explanation,
    )
    return RoadThreeModelComparison(
        asset_id=str(asset_id),
        status=status,
        horizon_steps=horizon_steps,
        forecast_interval=forecast_interval,
        candidate_origins=0,
        paired_sample_count=0,
        excluded_origin_count=0,
        paired_timestamps=(),
        persistence=empty,
        moving_average=empty_ma,
        prophet=empty_pr,
        train_rows=train_rows,
        holdout_rows=holdout_rows,
        evaluation_mode=evaluation_mode,
        explanation=explanation,
    )


def _forecast_metrics(y_true: np.ndarray, y_hat: np.ndarray) -> dict[str, float]:
    err = y_hat - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    return {"mae": round(mae, 6), "rmse": round(rmse, 6)}


def _steps_to_timedelta(steps: int, interval: str):
    from datetime import timedelta

    offset = pd.tseries.frequencies.to_offset(interval)
    base = pd.Timestamp("2020-01-01", tz="UTC")
    end = base + steps * offset
    delta = end.to_pydatetime() - base.to_pydatetime()
    if not isinstance(delta, timedelta):
        return timedelta(seconds=float(delta.total_seconds()))
    return delta


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


__all__ = [
    "OPTIONAL_HORIZON_STEPS",
    "PRIMARY_HORIZON_STEPS",
    "RoadModelEvalResult",
    "RoadThreeModelComparison",
    "evaluate_panel_three_models",
    "evaluate_three_models_chronological",
    "evaluate_three_models_multi_horizon",
]
