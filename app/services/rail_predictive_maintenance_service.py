"""Rail signalling-cabin predictive-maintenance orchestration over PostgreSQL telemetry.

U4.13.3 — single shared corridor XGBoost for ``signalling_cabin`` (SIG-*) assets only.
Distinct from rule-based Rail condition assessment (U4.4).
GET predict never trains. Does not mutate health/alerts. No auto-WO.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError, ValidationAppError
from app.domain.repositories import AssetRepository
from app.ml.artifacts import XGBOOST_RAIL_SIGNALLING_PDM_PATH
from app.ml.rail.constants import (
    DEFAULT_PDM_RESAMPLE_ENABLED,
    MIN_PDM_NEGATIVE_ROWS,
    MIN_PDM_POSITIVE_ROWS,
    MIN_PDM_TRAINING_ROWS,
    MODEL_VERSION_RAIL_XGBOOST,
    PDM_HISTORY_ROWS_PER_ASSET,
    RAIL_UTILITY_KIND,
    SIGNALLING_CABIN_ASSET_ID_PREFIX,
    SIGNALLING_CABIN_ASSET_TYPE,
)
from app.ml.rail.features import RailFeatureBuilder
from app.ml.rail.labeling import (
    add_rail_labels,
    label_distribution,
    label_strategy_name,
)
from app.ml.rail.pdm_dataset import RailPdmDatasetBuilder
from app.ml.rail.xgboost_model import (
    RailXGBoostArtifact,
    load_artifact,
    predict_rail_xgboost,
    train_rail_xgboost,
)


class RailPredictiveMaintenanceService:
    """
    Prepare signalling-cabin features, train shared XGBoost, and run inference.

    Shared corridor model for all SIG-* cabins (not per-asset, not zone-specific).
    Prediction never retrains. Artifact is cached after first successful load.
    """

    ASSESSMENT_KIND = "predictive_maintenance_model"
    MODEL_NAME = "rail_signalling_xgboost"

    def __init__(self, db: Session) -> None:
        self._db = db
        self._assets = AssetRepository(db)
        self._datasets = RailPdmDatasetBuilder(db)
        self._features = RailFeatureBuilder()
        self._artifact: RailXGBoostArtifact | None = None

    def load_dataset(
        self,
        *,
        asset_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 50_000,
        resample: bool = DEFAULT_PDM_RESAMPLE_ENABLED,
    ) -> pd.DataFrame:
        return self._datasets.build(
            asset_id=asset_id,
            start=start,
            end=end,
            limit=limit,
            resample=resample,
        )

    def prepare_features(
        self,
        *,
        asset_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 50_000,
        resample: bool = DEFAULT_PDM_RESAMPLE_ENABLED,
    ) -> pd.DataFrame:
        dataset = self.load_dataset(
            asset_id=asset_id,
            start=start,
            end=end,
            limit=limit,
            resample=resample,
        )
        return self._features.build(dataset)

    def train(
        self,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 100_000,
    ) -> dict[str, Any]:
        """
        Explicitly train Rail signalling-cabin XGBoost from telemetry + POC labels.

        Labels come from ``app.ml.rail.labeling`` (rail_health-band operational
        risk — POC ASSUMPTION, not certified RUL / RAMS). Does not mutate
        health/alerts.
        """
        features = self.prepare_features(
            start=start,
            end=end,
            limit=limit,
            resample=DEFAULT_PDM_RESAMPLE_ENABLED,
        )
        if features.empty:
            raise ValidationAppError(
                "No Rail signalling_cabin telemetry available in PostgreSQL for "
                "maintenance training. Run the Rail simulator first."
            )

        labelled = add_rail_labels(features)
        distribution = label_distribution(labelled)
        rows = int(len(labelled))
        positives = int(distribution.get("maintenance_risk", 0))
        negatives = int(distribution.get("normal", 0))
        if rows < MIN_PDM_TRAINING_ROWS:
            raise ValidationAppError(
                f"Insufficient Rail signalling_cabin training rows "
                f"({rows} < {MIN_PDM_TRAINING_ROWS}). "
                "Run the Rail simulator longer (mixed mode), then retry."
            )
        if positives < MIN_PDM_POSITIVE_ROWS or negatives < MIN_PDM_NEGATIVE_ROWS:
            raise ValidationAppError(
                "Insufficient class balance for Rail XGBoost training. "
                f"Need at least {MIN_PDM_POSITIVE_ROWS} positive and "
                f"{MIN_PDM_NEGATIVE_ROWS} negative samples; "
                f"got distribution={distribution}."
            )

        try:
            artifact = train_rail_xgboost(
                labelled, artifact_path=XGBOOST_RAIL_SIGNALLING_PDM_PATH
            )
        except ValueError as exc:
            raise ValidationAppError(str(exc)) from exc

        self._artifact = artifact
        return {
            "status": "trained",
            "model": self.MODEL_NAME,
            "model_version": artifact.model_version,
            "utility_kind": RAIL_UTILITY_KIND,
            "assessment_kind": self.ASSESSMENT_KIND,
            "artifact_path": XGBOOST_RAIL_SIGNALLING_PDM_PATH.name,
            "trained_at": artifact.trained_at,
            "training_window": artifact.training_window,
            "rows": rows,
            "assets": int(labelled["asset_id"].nunique()),
            "label_distribution": distribution,
            "label_strategy": artifact.training_metadata.get(
                "label_strategy", label_strategy_name()
            ),
            "validation_metrics": artifact.training_metadata.get(
                "validation_metrics", {}
            ),
            "feature_names": list(artifact.feature_names),
        }

    def predict_all(self) -> list[dict[str, Any]]:
        return self._predict(asset_id=None)

    def predict_asset(self, asset_id: str) -> dict[str, Any]:
        asset = self._assets.get(asset_id)
        if asset is None:
            raise NotFoundError(f"Asset not found: {asset_id}")
        if (
            asset.utility_kind != RAIL_UTILITY_KIND
            or asset.type != SIGNALLING_CABIN_ASSET_TYPE
            or not str(asset.id).upper().startswith(SIGNALLING_CABIN_ASSET_ID_PREFIX)
        ):
            raise ValidationAppError(
                f"Rail PdM supports utility=rail "
                f"type={SIGNALLING_CABIN_ASSET_TYPE} ({SIGNALLING_CABIN_ASSET_ID_PREFIX}*); "
                f"{asset_id} is utility={asset.utility_kind} type={asset.type}."
            )
        predictions = self._predict(asset_id=asset_id)
        if not predictions:
            raise NotFoundError(
                "No Rail signalling_cabin maintenance telemetry found for asset: "
                f"{asset_id}"
            )
        return predictions[0]

    def status(self) -> dict[str, Any]:
        artifact = load_artifact(XGBOOST_RAIL_SIGNALLING_PDM_PATH)
        exists = artifact is not None
        return {
            "model": self.MODEL_NAME,
            "model_version": artifact.model_version if artifact else None,
            "utility_kind": RAIL_UTILITY_KIND,
            "assessment_kind": self.ASSESSMENT_KIND,
            "artifact_exists": exists,
            "artifact_path": XGBOOST_RAIL_SIGNALLING_PDM_PATH.name,
            "last_training_time": artifact.trained_at if artifact else None,
            "training_window": artifact.training_window if artifact else {},
            "training_metadata": artifact.training_metadata if artifact else {},
            "inference": "available" if exists else "train_required",
            "expected_model_version": MODEL_VERSION_RAIL_XGBOOST,
        }

    def _predict(self, *, asset_id: str | None) -> list[dict[str, Any]]:
        artifact = self._ensure_artifact()
        features = self.prepare_features(
            asset_id=asset_id,
            limit=100_000 if asset_id is None else PDM_HISTORY_ROWS_PER_ASSET,
            resample=DEFAULT_PDM_RESAMPLE_ENABLED,
        )
        if features.empty:
            return []

        latest = (
            features.sort_values(["asset_id", "time"], kind="mergesort")
            .groupby("asset_id", as_index=False)
            .tail(1)
            .reset_index(drop=True)
        )
        probabilities, contributions = predict_rail_xgboost(artifact, latest)
        generated_at = datetime.now(timezone.utc)

        output: list[dict[str, Any]] = []
        for row_index, (_, row) in enumerate(latest.iterrows()):
            probability = float(probabilities[row_index])
            evidence = {
                "power_draw_kw": _maybe_float(row.get("power_draw_kw")),
                "signal_ok": _maybe_float(row.get("signal_ok")),
                "interlocking_ok": _maybe_float(row.get("interlocking_ok")),
                "power_deviation_frac": _maybe_float(row.get("power_deviation_frac")),
                "asset_type": str(row.get("asset_type") or SIGNALLING_CABIN_ASSET_TYPE),
            }
            output.append(
                {
                    "asset_id": str(row["asset_id"]),
                    "asset_name": str(row.get("asset_name") or row["asset_id"]),
                    "utility_kind": RAIL_UTILITY_KIND,
                    "affected_zone": str(row.get("zone") or "") or None,
                    "model_name": self.MODEL_NAME,
                    "model_version": artifact.model_version,
                    "assessment_kind": self.ASSESSMENT_KIND,
                    "prediction": "maintenance_risk"
                    if probability >= 0.5
                    else "normal",
                    "maintenance_risk": round(probability, 4),
                    "risk_probability": round(probability, 4),
                    "risk_level": self._risk_level(probability),
                    "model_certainty": round(0.5 + abs(probability - 0.5), 4),
                    "top_contributing_features": self._top_contributors(
                        artifact.feature_names,
                        contributions[row_index],
                    ),
                    "feature_evidence": evidence,
                    "generated_at": generated_at,
                    "model_available": True,
                }
            )
        return sorted(output, key=lambda item: item["maintenance_risk"], reverse=True)

    def _ensure_artifact(self) -> RailXGBoostArtifact:
        if self._artifact is not None:
            return self._artifact
        artifact = load_artifact(XGBOOST_RAIL_SIGNALLING_PDM_PATH)
        if artifact is None:
            raise ValidationAppError(
                "Rail signalling-cabin XGBoost model not trained. Call POST "
                "/api/predictions/rail/maintenance/train before requesting "
                "predictions."
            )
        self._artifact = artifact
        return artifact

    @staticmethod
    def _risk_level(probability: float) -> str:
        if probability >= 0.85:
            return "critical"
        if probability >= 0.65:
            return "high"
        if probability >= 0.40:
            return "medium"
        return "low"

    @staticmethod
    def _top_contributors(
        feature_names: list[str],
        contributions: Any,
        *,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        ranked = sorted(
            zip(feature_names, contributions, strict=True),
            key=lambda item: abs(float(item[1])),
            reverse=True,
        )[:limit]
        return [
            {
                "feature": name,
                "contribution": round(float(value), 5),
                "direction": "increases_risk" if float(value) >= 0 else "reduces_risk",
            }
            for name, value in ranked
        ]


def _maybe_float(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


__all__ = ["RailPredictiveMaintenanceService"]
