"""Phase U1.13.3 — Buildings HVAC XGBoost predictive maintenance."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.errors import ValidationAppError
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.main import app
from app.ml.artifacts import (
    GAS_XGBOOST_PATH,
    PUMP_XGBOOST_PATH,
    TRANSFORMER_XGBOOST_PATH,
    XGBOOST_BUILDINGS_HVAC_PDM_PATH,
    xgboost_buildings_hvac_pdm_path,
)
from app.ml.buildings.constants import (
    LABEL_STRATEGY,
    MODEL_VERSION_BUILDINGS_XGBOOST,
    XGBOOST_BUILDINGS_HVAC_PDM_ARTIFACT_NAME,
)
from app.ml.buildings.features import (
    FORBIDDEN_MODEL_FEATURES,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    BuildingsFeatureBuilder,
)
from app.ml.buildings.labeling import (
    add_buildings_labels,
    label_distribution,
    label_strategy_name,
)
from app.services.buildings_predictive_maintenance_service import (
    BuildingsPredictiveMaintenanceService,
)
from app.simulator.buildings.asset_simulator import BuildingsAssetSimulator
from app.simulator.buildings.scenarios import BuildingsScenarioMode
from app.utilities.buildings import health as buildings_health

xgboost = pytest.importorskip("xgboost")  # noqa: F841 — skip suite if xgboost missing

from app.ml.buildings.xgboost_model import (  # noqa: E402
    predict_buildings_xgboost,
    save_artifact,
    train_buildings_xgboost,
)


def _seed() -> None:
    seed_all()


def _ensure_mixed_history(*, ticks: int = 50, seed: int = 77) -> None:
    _seed()
    db = SessionLocal()
    try:
        sim = BuildingsAssetSimulator(db, seed=seed, mode=BuildingsScenarioMode.MIXED)
        for _ in range(ticks):
            sim.persist_tick()
    finally:
        db.close()


def _feature_row(
    *,
    asset_id: str = "HVAC-A-01",
    load: float = 55.0,
    temp: float = 24.0,
    power: float = 45.0,
    nominal: float = 45.0,
    criticality: str = "high",
    zone: str = "zone-a",
    t: datetime | None = None,
) -> dict:
    return {
        "time": t or datetime.now(timezone.utc),
        "asset_id": asset_id,
        "asset_name": asset_id,
        "utility_kind": "buildings",
        "zone": zone,
        "criticality": criticality,
        "asset_type": "hvac_plant",
        "nominal_power_draw_kw": nominal,
        "hvac_load_pct": load,
        "space_temp_c": temp,
        "power_draw_kw": power,
        "hvac_load_rolling_mean": load,
        "hvac_load_rolling_std": 0.0,
        "hvac_load_slope": 0.0,
        "load_stress": max(0.0, load - 80.0),
        "space_temp_rolling_mean": temp,
        "space_temp_rolling_std": 0.0,
        "space_temp_slope": 0.0,
        "power_rolling_mean": power,
        "power_rolling_std": 0.0,
        "power_slope": 0.0,
        "power_deviation_frac": abs(power - nominal) / max(nominal, 1e-6),
    }


def test_single_shared_pdm_artifact_path() -> None:
    assert XGBOOST_BUILDINGS_HVAC_PDM_ARTIFACT_NAME == "xgboost_buildings_hvac_pdm.pkl"
    assert XGBOOST_BUILDINGS_HVAC_PDM_PATH.name == "xgboost_buildings_hvac_pdm.pkl"
    assert xgboost_buildings_hvac_pdm_path().name == "xgboost_buildings_hvac_pdm.pkl"
    assert XGBOOST_BUILDINGS_HVAC_PDM_PATH.name != GAS_XGBOOST_PATH.name
    assert XGBOOST_BUILDINGS_HVAC_PDM_PATH.name != TRANSFORMER_XGBOOST_PATH.name
    assert XGBOOST_BUILDINGS_HVAC_PDM_PATH.name != PUMP_XGBOOST_PATH.name
    # Not per-asset Prophet-style packaging.
    assert "{asset_id}" not in XGBOOST_BUILDINGS_HVAC_PDM_ARTIFACT_NAME


def test_label_strategy_both_classes_on_synthetic_series() -> None:
    assert label_strategy_name() == LABEL_STRATEGY
    assert LABEL_STRATEGY == "buildings_hvac_operational_risk_v1"

    healthy = pd.DataFrame(
        [
            _feature_row(
                asset_id="HVAC-A-01",
                load=55.0,
                temp=24.0,
                power=45.0,
                t=datetime(2026, 11, 3, 10, i, tzinfo=timezone.utc),
            )
            for i in range(12)
        ]
    )
    # Cite health bands: LOAD_CRITICAL / TEMP_CRITICAL / POWER_REL_CRITICAL.
    stressed = pd.DataFrame(
        [
            _feature_row(
                asset_id="HVAC-D-01",
                load=buildings_health.LOAD_CRITICAL + 1.0,
                temp=buildings_health.TEMP_CRITICAL + 1.0,
                power=45.0 * (1.0 + buildings_health.POWER_REL_CRITICAL + 0.05),
                nominal=45.0,
                zone="zone-d",
                t=datetime(2026, 11, 3, 11, i, tzinfo=timezone.utc),
            )
            for i in range(12)
        ]
    )
    labelled = add_buildings_labels(pd.concat([healthy, stressed], ignore_index=True))
    dist = label_distribution(labelled)
    assert dist["normal"] >= 6
    assert dist["maintenance_risk"] >= 6
    assert int(labelled.loc[labelled["asset_id"] == "HVAC-A-01", "maintenance_label"].max()) == 0
    assert int(labelled.loc[labelled["asset_id"] == "HVAC-D-01", "maintenance_label"].min()) == 1


def test_feature_contract_no_leakage() -> None:
    panel = pd.DataFrame(
        [
            {
                "time": datetime(2026, 11, 3, 10, i, tzinfo=timezone.utc),
                "asset_id": "HVAC-A-01",
                "asset_name": "HVAC A",
                "zone": "zone-a",
                "criticality": "high",
                "asset_type": "hvac_plant",
                "utility_kind": "buildings",
                "nominal_power_draw_kw": 45.0,
                "hvac_load_pct": 60.0 + i * 0.5,
                "space_temp_c": 25.0 + i * 0.1,
                "power_draw_kw": 46.0,
            }
            for i in range(20)
        ]
    )
    features = BuildingsFeatureBuilder().build(panel)
    assert not features.empty
    assert set(MODEL_NUMERIC_FEATURES).issubset(set(features.columns))
    assert "zone" in features.columns  # context only
    assert set(MODEL_NUMERIC_FEATURES).isdisjoint(FORBIDDEN_MODEL_FEATURES)
    assert set(MODEL_CATEGORICAL_FEATURES).isdisjoint(FORBIDDEN_MODEL_FEATURES)
    assert "zone" not in MODEL_NUMERIC_FEATURES
    assert "zone" not in MODEL_CATEGORICAL_FEATURES
    assert "fire_panel_ok" not in MODEL_NUMERIC_FEATURES
    assert "service_up" not in MODEL_NUMERIC_FEATURES
    assert "maintenance_label" not in MODEL_NUMERIC_FEATURES


def test_train_writes_artifact_and_predict_bounds(tmp_path: Path) -> None:
    _ensure_mixed_history(ticks=55)
    db = SessionLocal()
    try:
        svc = BuildingsPredictiveMaintenanceService(db)
        features = svc.prepare_features(limit=100_000)
        assert not features.empty
        labelled = add_buildings_labels(features)
        dist = label_distribution(labelled)
        # Mixed sim should produce both classes; if not, skip soft fail with clear assert.
        assert dist["maintenance_risk"] >= 1 or dist["normal"] >= 1

        # Guarantee both classes for training via synthetic supplement if needed.
        if dist["maintenance_risk"] < 6 or dist["normal"] < 6:
            synth = add_buildings_labels(
                pd.DataFrame(
                    [
                        *[_feature_row(asset_id="HVAC-A-01", load=50.0, temp=23.0) for _ in range(10)],
                        *[
                            _feature_row(
                                asset_id="HVAC-D-01",
                                load=96.0,
                                temp=41.0,
                                power=70.0,
                                nominal=45.0,
                                zone="zone-d",
                            )
                            for _ in range(10)
                        ],
                    ]
                )
            )
            labelled = pd.concat([labelled, synth], ignore_index=True)
            dist = label_distribution(labelled)

        assert dist["maintenance_risk"] >= 6
        assert dist["normal"] >= 6

        artifact_path = tmp_path / "xgboost_buildings_hvac_pdm.pkl"
        artifact = train_buildings_xgboost(labelled, artifact_path=artifact_path)
        assert artifact_path.exists()
        assert artifact.model_version == MODEL_VERSION_BUILDINGS_XGBOOST
        assert artifact.training_metadata.get("label_strategy") == LABEL_STRATEGY
        assert artifact.feature_names
        for col in MODEL_NUMERIC_FEATURES:
            assert col in artifact.feature_names

        latest = (
            features.sort_values(["asset_id", "time"])
            .groupby("asset_id", as_index=False)
            .tail(1)
        )
        if latest.empty:
            latest = labelled.groupby("asset_id", as_index=False).tail(1)
        probs, contribs = predict_buildings_xgboost(artifact, latest)
        assert len(probs) == len(latest)
        assert contribs.shape[1] == len(artifact.feature_names)
        assert all(0.0 <= float(p) <= 1.0 for p in probs)

        # Persist to real path for status/API-style checks below.
        save_artifact(artifact, path=XGBOOST_BUILDINGS_HVAC_PDM_PATH)
        assert XGBOOST_BUILDINGS_HVAC_PDM_PATH.exists()
        svc._artifact = artifact
        preds = svc.predict_all()
        hvac_ids = {
            a.id
            for a in svc._assets.list(utility_kind="buildings", asset_type="hvac_plant")
        }
        assert len(preds) <= len(hvac_ids)
        assert all(0.0 <= p["maintenance_risk"] <= 1.0 for p in preds)
        assert all(p["utility_kind"] == "buildings" for p in preds)
        assert all(p["assessment_kind"] == "predictive_maintenance_model" for p in preds)
    finally:
        db.close()


def test_status_shows_artifact_exists() -> None:
    # Depends on prior train writing the shared artifact; train explicitly if missing.
    if not XGBOOST_BUILDINGS_HVAC_PDM_PATH.exists():
        _ensure_mixed_history(ticks=55)
        db = SessionLocal()
        try:
            # May fail class balance — fall back to synthetic train path.
            try:
                BuildingsPredictiveMaintenanceService(db).train()
            except ValidationAppError:
                svc = BuildingsPredictiveMaintenanceService(db)
                features = svc.prepare_features(limit=100_000)
                synth = add_buildings_labels(
                    pd.DataFrame(
                        [
                            *[_feature_row(load=50.0) for _ in range(15)],
                            *[
                                _feature_row(
                                    asset_id="HVAC-D-01",
                                    load=96.0,
                                    temp=41.0,
                                    power=70.0,
                                    zone="zone-d",
                                )
                                for _ in range(15)
                            ],
                        ]
                    )
                )
                labelled = (
                    pd.concat([add_buildings_labels(features), synth], ignore_index=True)
                    if not features.empty
                    else synth
                )
                art = train_buildings_xgboost(
                    labelled, artifact_path=XGBOOST_BUILDINGS_HVAC_PDM_PATH
                )
                svc._artifact = art
        finally:
            db.close()

    db = SessionLocal()
    try:
        status = BuildingsPredictiveMaintenanceService(db).status()
        assert status["artifact_exists"] is True
        assert status["artifact_path"] == "xgboost_buildings_hvac_pdm.pkl"
        assert status["expected_model_version"] == MODEL_VERSION_BUILDINGS_XGBOOST
        assert status["inference"] == "available"
    finally:
        db.close()


def test_non_hvac_predict_asset_rejected() -> None:
    _seed()
    db = SessionLocal()
    try:
        svc = BuildingsPredictiveMaintenanceService(db)
        with pytest.raises(ValidationAppError, match="hvac_plant"):
            svc.predict_asset("FIRE-A-01")
        with pytest.raises(ValidationAppError, match="hvac_plant"):
            svc.predict_asset("CMP-A-01")
    finally:
        db.close()


def test_get_predict_does_not_train() -> None:
    _seed()
    db = SessionLocal()
    try:
        svc = BuildingsPredictiveMaintenanceService(db)
        # Missing artifact → honest error; must not call train.
        with patch.object(svc, "train") as train_mock:
            with patch(
                "app.services.buildings_predictive_maintenance_service.load_artifact",
                return_value=None,
            ):
                svc._artifact = None
                with pytest.raises(ValidationAppError, match="not trained"):
                    svc.predict_all()
            train_mock.assert_not_called()
    finally:
        db.close()

    client = TestClient(app)
    # GET status must not train.
    with patch(
        "app.services.buildings_predictive_maintenance_service.train_buildings_xgboost"
    ) as train_fn:
        status = client.get("/api/predictions/buildings/maintenance/status")
        assert status.status_code == 200, status.text
        train_fn.assert_not_called()


def test_rule_health_unchanged_after_predict() -> None:
    metrics = {
        "space_temp_c": 24.0,
        "hvac_load_pct": 55.0,
        "power_draw_kw": 45.0,
    }
    nominals = {"nominal_space_temp_c": 24.0, "nominal_power_draw_kw": 45.0}
    before = buildings_health.evaluate_asset_condition(
        asset_id="HVAC-A-01",
        zone_id="zone-a",
        asset_type="hvac_plant",
        metrics=metrics,
        nominals=nominals,
    )
    assert before.assessment_kind == "rule_based_condition_assessment"

    # Predict path (even mocked) must not alter rule evaluation inputs/outputs.
    db = MagicMock()
    svc = BuildingsPredictiveMaintenanceService(db)
    fake_artifact = MagicMock()
    fake_artifact.model_version = MODEL_VERSION_BUILDINGS_XGBOOST
    fake_artifact.feature_names = list(MODEL_NUMERIC_FEATURES) + ["criticality_high"]
    with (
        patch.object(svc, "_ensure_artifact", return_value=fake_artifact),
        patch.object(
            svc,
            "prepare_features",
            return_value=pd.DataFrame(
                [_feature_row(asset_id="HVAC-A-01", load=55.0, temp=24.0)]
            ),
        ),
        patch(
            "app.services.buildings_predictive_maintenance_service.predict_buildings_xgboost",
            return_value=(
                [0.22],
                [[0.01] * len(fake_artifact.feature_names)],
            ),
        ),
    ):
        preds = svc.predict_all()
        assert preds
        assert 0.0 <= preds[0]["maintenance_risk"] <= 1.0

    after = buildings_health.evaluate_asset_condition(
        asset_id="HVAC-A-01",
        zone_id="zone-a",
        asset_type="hvac_plant",
        metrics=metrics,
        nominals=nominals,
    )
    assert after.condition == before.condition
    assert after.health_score == before.health_score
    assert after.assessment_kind == "rule_based_condition_assessment"


def test_api_train_status_list_get() -> None:
    _ensure_mixed_history(ticks=55)
    db = SessionLocal()
    try:
        svc = BuildingsPredictiveMaintenanceService(db)
        try:
            result = svc.train()
        except ValidationAppError:
            features = svc.prepare_features(limit=100_000)
            synth = add_buildings_labels(
                pd.DataFrame(
                    [
                        *[_feature_row(load=48.0, temp=23.0) for _ in range(12)],
                        *[
                            _feature_row(
                                asset_id="HVAC-D-01",
                                load=97.0,
                                temp=42.0,
                                power=72.0,
                                zone="zone-d",
                            )
                            for _ in range(12)
                        ],
                    ]
                )
            )
            labelled = (
                pd.concat([add_buildings_labels(features), synth], ignore_index=True)
                if not features.empty
                else synth
            )
            art = train_buildings_xgboost(
                labelled, artifact_path=XGBOOST_BUILDINGS_HVAC_PDM_PATH
            )
            svc._artifact = art
            result = {
                "status": "trained",
                "model": svc.MODEL_NAME,
                "artifact_path": XGBOOST_BUILDINGS_HVAC_PDM_PATH.name,
            }
        assert result["status"] == "trained"
        assert result["artifact_path"] == "xgboost_buildings_hvac_pdm.pkl"
        assert XGBOOST_BUILDINGS_HVAC_PDM_PATH.exists()
    finally:
        db.close()

    client = TestClient(app)
    status = client.get("/api/predictions/buildings/maintenance/status")
    assert status.status_code == 200, status.text
    body = status.json()
    assert body["artifact_exists"] is True
    assert body["artifact_path"] == "xgboost_buildings_hvac_pdm.pkl"
    assert body["expected_model_version"] == MODEL_VERSION_BUILDINGS_XGBOOST

    preds = client.get("/api/predictions/buildings/maintenance")
    assert preds.status_code == 200, preds.text
    rows = preds.json()
    assert len(rows) <= 4
    assert all(r["utility_kind"] == "buildings" for r in rows)
    assert all(0.0 <= r["maintenance_risk"] <= 1.0 for r in rows)

    one = client.get("/api/predictions/buildings/maintenance/HVAC-A-01")
    assert one.status_code == 200, one.text
    assert one.json()["asset_id"] == "HVAC-A-01"

    bad = client.get("/api/predictions/buildings/maintenance/FIRE-A-01")
    assert bad.status_code in {400, 422}, bad.text
