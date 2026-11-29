"""Renewables inverter predictive-maintenance orchestration over PostgreSQL telemetry.

U2.13.3 — single shared corridor XGBoost for ``inverter_station`` assets only.
Distinct from rule-based Renewables condition assessment (U2.4).
GET predict never trains. Does not mutate health/alerts. No auto-WO.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError, ValidationAppError
from app.domain.repositories import AssetRepository
from app.ml.artifacts import XGBOOST_RENEWABLES_INVERTER_PDM_PATH
from app.ml.renewables.constants import (
    DEFAULT_PDM_RESAMPLE_ENABLED,
    INVERTER_STATION_ASSET_TYPE,
    MIN_PDM_NEGATIVE_ROWS,
    MIN_PDM_POSITIVE_ROWS,
    MIN_PDM_TRAINING_ROWS,
    MODEL_VERSION_RENEWABLES_XGBOOST,
    PDM_HISTORY_ROWS_PER_ASSET,
    RENEWABLES_UTILITY_KIND,
)
from app.ml.renewables.features import RenewablesFeatureBuilder
from app.ml.renewables.labeling import (
    add_renewables_labels,
    label_distribution,
    label_strategy_name,
)
from app.ml.renewables.pdm_dataset import RenewablesPdmDatasetBuilder
from app.ml.renewables.xgboost_model import (
    RenewablesXGBoostArtifact,
    load_artifact,
    predict_renewables_xgboost,
    train_renewables_xgboost,
)


class RenewablesPredictiveMaintenanceService:
    """
    Prepare inverter features, train shared XGBoost, and run inference.

    Shared corridor model for all inverter stations (not per-asset, not zone-specific).
    Prediction never retrains. Artifact is cached after first successful load.
    """

    ASSESSMENT_KIND = "predictive_maintenance_model"
    MODEL_NAME = "renewables_inverter_xgboost"

    def __init__(self, db: Session) -> None:
        self._db = db
        self._assets = AssetRepository(db)
        self._datasets = RenewablesPdmDatasetBuilder(db)
        self._features = RenewablesFeatureBuilder()
        self._artifact: RenewablesXGBoostArtifact | None = None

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
        Explicitly train Renewables inverter XGBoost from telemetry + POC labels.

        Labels come from ``app.ml.renewables.labeling`` (health-band operational
        risk — POC ASSUMPTION, not certified RUL). Does not mutate health/alerts.
        """
        features = self.prepare_features(
            start=start,
            end=end,
            limit=limit,
            resample=DEFAULT_PDM_RESAMPLE_ENABLED,
        )
        if features.empty:
            raise ValidationAppError(
                "No Renewables inverter telemetry available in PostgreSQL for "
                "maintenance training. Run the Renewables simulator first."
            )

        labelled = add_renewables_labels(features)
        distribution = label_distribution(labelled)
        rows = int(len(labelled))
        positives = int(distribution.get("maintenance_risk", 0))
        negatives = int(distribution.get("normal", 0))
        if rows < MIN_PDM_TRAINING_ROWS:
            raise ValidationAppError(
                f"Insufficient Renewables inverter training rows "
                f"({rows} < {MIN_PDM_TRAINING_ROWS}). "
                "Run the Renewables simulator longer (mixed mode), then retry."
            )
        if positives < MIN_PDM_POSITIVE_ROWS or negatives < MIN_PDM_NEGATIVE_ROWS:
            raise ValidationAppError(
                "Insufficient class balance for Renewables XGBoost training. "
                f"Need at least {MIN_PDM_POSITIVE_ROWS} positive and "
                f"{MIN_PDM_NEGATIVE_ROWS} negative samples; "
                f"got distribution={distribution}."
            )

        try:
            artifact = train_renewables_xgboost(
                labelled, artifact_path=XGBOOST_RENEWABLES_INVERTER_PDM_PATH
            )
        except ValueError as exc:
            raise ValidationAppError(str(exc)) from exc

        self._artifact = artifact
        return {
            "status": "trained",
            "model": self.MODEL_NAME,
            "model_version": artifact.model_version,
            "utility_kind": RENEWABLES_UTILITY_KIND,
            "assessment_kind": self.ASSESSMENT_KIND,
            "artifact_path": XGBOOST_RENEWABLES_INVERTER_PDM_PATH.name,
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
            asset.utility_kind != RENEWABLES_UTILITY_KIND
            or asset.type != INVERTER_STATION_ASSET_TYPE
        ):
            raise ValidationAppError(
                f"Renewables PdM supports utility=renewables "
                f"type={INVERTER_STATION_ASSET_TYPE}; "
                f"{asset_id} is utility={asset.utility_kind} type={asset.type}."
            )
        predictions = self._predict(asset_id=asset_id)
        if not predictions:
            raise NotFoundError(
                f"No Renewables inverter maintenance telemetry found for asset: {asset_id}"
            )
        return predictions[0]

    def status(self) -> dict[str, Any]:
        artifact = load_artifact(XGBOOST_RENEWABLES_INVERTER_PDM_PATH)
        exists = artifact is not None
        return {
            "model": self.MODEL_NAME,
            "model_version": artifact.model_version if artifact else None,
            "utility_kind": RENEWABLES_UTILITY_KIND,
            "assessment_kind": self.ASSESSMENT_KIND,
            "artifact_exists": exists,
            "artifact_path": XGBOOST_RENEWABLES_INVERTER_PDM_PATH.name,
            "last_training_time": artifact.trained_at if artifact else None,
            "training_window": artifact.training_window if artifact else {},
            "training_metadata": artifact.training_metadata if artifact else {},
            "inference": "available" if exists else "train_required",
            "expected_model_version": MODEL_VERSION_RENEWABLES_XGBOOST,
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
        probabilities, contributions = predict_renewables_xgboost(artifact, latest)
        generated_at = datetime.now(timezone.utc)

        output: list[dict[str, Any]] = []
        for row_index, (_, row) in enumerate(latest.iterrows()):
            probability = float(probabilities[row_index])
            evidence = {
                "active_power_kw": _maybe_float(row.get("active_power_kw")),
                "inverter_efficiency_pct": _maybe_float(
                    row.get("inverter_efficiency_pct")
                ),
                "inverter_online": _maybe_float(row.get("inverter_online")),
                "power_shortfall_frac": _maybe_float(row.get("power_shortfall_frac")),
                "efficiency_drop_pp": _maybe_float(row.get("efficiency_drop_pp")),
                "asset_type": str(row.get("asset_type") or INVERTER_STATION_ASSET_TYPE),
            }
            output.append(
                {
                    "asset_id": str(row["asset_id"]),
                    "asset_name": str(row.get("asset_name") or row["asset_id"]),
                    "utility_kind": RENEWABLES_UTILITY_KIND,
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

    def _ensure_artifact(self) -> RenewablesXGBoostArtifact:
        if self._artifact is not None:
            return self._artifact
        artifact = load_artifact(XGBOOST_RENEWABLES_INVERTER_PDM_PATH)
        if artifact is None:
            raise ValidationAppError(
                "Renewables inverter XGBoost model not trained. Call POST "
                "/api/predictions/renewables/maintenance/train before requesting "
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


__all__ = ["RenewablesPredictiveMaintenanceService"]
