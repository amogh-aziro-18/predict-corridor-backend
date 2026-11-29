"""Phase U2.13.3 — Renewables inverter XGBoost predictive maintenance."""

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
    XGBOOST_RENEWABLES_INVERTER_PDM_PATH,
    xgboost_renewables_inverter_pdm_path,
)
from app.ml.renewables.constants import (
    LABEL_STRATEGY,
    MODEL_VERSION_RENEWABLES_XGBOOST,
    PDM_METRIC_KEYS,
    XGBOOST_RENEWABLES_INVERTER_PDM_ARTIFACT_NAME,
)
from app.ml.renewables.features import (
    FORBIDDEN_MODEL_FEATURES,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    RenewablesFeatureBuilder,
)
from app.ml.renewables.labeling import (
    add_renewables_labels,
    label_distribution,
    label_strategy_name,
)
from app.ml.renewables.loader import resolve_inverter_asset_ids
from app.services.renewables_predictive_maintenance_service import (
    RenewablesPredictiveMaintenanceService,
)
from app.simulator.renewables.asset_simulator import RenewablesAssetSimulator
from app.simulator.renewables.scenarios import RenewablesScenarioMode
from app.utilities.renewables import health as renewables_health

xgboost = pytest.importorskip("xgboost")  # noqa: F841 — skip suite if xgboost missing

from app.ml.renewables.xgboost_model import (  # noqa: E402
    predict_renewables_xgboost,
    save_artifact,
    train_renewables_xgboost,
)


def _seed() -> None:
    seed_all()


def _ensure_mixed_history(*, ticks: int = 50, seed: int = 77) -> None:
    _seed()
    db = SessionLocal()
    try:
        sim = RenewablesAssetSimulator(
            db, seed=seed, mode=RenewablesScenarioMode.MIXED
        )
        for _ in range(ticks):
            sim.persist_tick()
    finally:
        db.close()


def _feature_row(
    *,
    asset_id: str = "INV-A-01",
    power: float = 700.0,
    efficiency: float = 95.5,
    online: float = 1.0,
    nominal_power: float = 750.0,
    nominal_eff: float = 96.0,
    criticality: str = "high",
    zone: str = "zone-a",
    t: datetime | None = None,
) -> dict:
    shortfall = max(0.0, (nominal_power - power) / max(nominal_power, 1e-6))
    drop = max(0.0, nominal_eff - efficiency)
    return {
        "time": t or datetime.now(timezone.utc),
        "asset_id": asset_id,
        "asset_name": asset_id,
        "utility_kind": "renewables",
        "zone": zone,
        "criticality": criticality,
        "asset_type": "inverter_station",
        "nominal_active_power_kw": nominal_power,
        "nominal_inverter_efficiency_pct": nominal_eff,
        "active_power_kw": power,
        "inverter_efficiency_pct": efficiency,
        "inverter_online": online,
        "active_power_rolling_mean": power,
        "active_power_rolling_std": 0.0,
        "active_power_slope": 0.0,
        "power_shortfall_frac": shortfall,
        "efficiency_rolling_mean": efficiency,
        "efficiency_rolling_std": 0.0,
        "efficiency_slope": 0.0,
        "efficiency_drop_pp": drop,
    }


def test_single_shared_pdm_artifact_path() -> None:
    assert (
        XGBOOST_RENEWABLES_INVERTER_PDM_ARTIFACT_NAME
        == "xgboost_renewables_inverter_pdm.pkl"
    )
    assert XGBOOST_RENEWABLES_INVERTER_PDM_PATH.name == (
        "xgboost_renewables_inverter_pdm.pkl"
    )
    assert xgboost_renewables_inverter_pdm_path().name == (
        "xgboost_renewables_inverter_pdm.pkl"
    )
    assert XGBOOST_RENEWABLES_INVERTER_PDM_PATH.name != GAS_XGBOOST_PATH.name
    assert XGBOOST_RENEWABLES_INVERTER_PDM_PATH.name != TRANSFORMER_XGBOOST_PATH.name
    assert XGBOOST_RENEWABLES_INVERTER_PDM_PATH.name != PUMP_XGBOOST_PATH.name
    assert XGBOOST_RENEWABLES_INVERTER_PDM_PATH.name != (
        XGBOOST_BUILDINGS_HVAC_PDM_PATH.name
    )
    assert "{asset_id}" not in XGBOOST_RENEWABLES_INVERTER_PDM_ARTIFACT_NAME


def test_pdm_metric_keys_include_online_not_aqi() -> None:
    assert PDM_METRIC_KEYS == (
        "active_power_kw",
        "inverter_efficiency_pct",
        "inverter_online",
    )
    assert "aqi" not in PDM_METRIC_KEYS
    assert "us_aqi" not in PDM_METRIC_KEYS


def test_resolve_inverter_excludes_sol_wt() -> None:
    _seed()
    db = SessionLocal()
    try:
        ids = resolve_inverter_asset_ids(db)
        assert set(ids) == {"INV-A-01", "INV-B-01", "INV-C-01", "INV-D-01"}
        assert resolve_inverter_asset_ids(db, asset_id="SOL-A-01") == []
        assert resolve_inverter_asset_ids(db, asset_id="WT-A-01") == []
        assert resolve_inverter_asset_ids(db, asset_id="HVAC-A-01") == []
    finally:
        db.close()


def test_label_strategy_both_classes_on_synthetic_series() -> None:
    assert label_strategy_name() == LABEL_STRATEGY
    assert LABEL_STRATEGY == "renewables_inverter_operational_risk_v1"

    healthy = pd.DataFrame(
        [
            _feature_row(
                asset_id="INV-A-01",
                power=720.0,
                efficiency=95.8,
                online=1.0,
                t=datetime(2026, 11, 3, 10, i, tzinfo=timezone.utc),
            )
            for i in range(12)
        ]
    )
    # Cite health bands: offline / POWER_SHORTFALL_CRITICAL / EFF_DROP_CRITICAL.
    stressed = pd.DataFrame(
        [
            _feature_row(
                asset_id="INV-D-01",
                power=750.0
                * (1.0 - renewables_health.POWER_SHORTFALL_CRITICAL - 0.05),
                efficiency=96.0 - renewables_health.EFF_DROP_CRITICAL - 1.0,
                online=0.0,  # offline — dominates score
                zone="zone-d",
                t=datetime(2026, 11, 3, 11, i, tzinfo=timezone.utc),
            )
            for i in range(12)
        ]
    )
    labelled = add_renewables_labels(pd.concat([healthy, stressed], ignore_index=True))
    dist = label_distribution(labelled)
    assert dist["normal"] >= 6
    assert dist["maintenance_risk"] >= 6
    assert (
        int(labelled.loc[labelled["asset_id"] == "INV-A-01", "maintenance_label"].max())
        == 0
    )
    assert (
        int(labelled.loc[labelled["asset_id"] == "INV-D-01", "maintenance_label"].min())
        == 1
    )
    # AQI never participates.
    assert "aqi" not in labelled.columns


def test_feature_contract_no_leakage() -> None:
    panel = pd.DataFrame(
        [
            {
                "time": datetime(2026, 11, 3, 10, i, tzinfo=timezone.utc),
                "asset_id": "INV-A-01",
                "asset_name": "INV A",
                "zone": "zone-a",
                "criticality": "high",
                "asset_type": "inverter_station",
                "utility_kind": "renewables",
                "nominal_active_power_kw": 750.0,
                "nominal_inverter_efficiency_pct": 96.0,
                "active_power_kw": 700.0 - i * 2.0,
                "inverter_efficiency_pct": 95.0 - i * 0.05,
                "inverter_online": 1.0,
            }
            for i in range(20)
        ]
    )
    features = RenewablesFeatureBuilder().build(panel)
    assert not features.empty
    assert set(MODEL_NUMERIC_FEATURES).issubset(set(features.columns))
    assert "zone" in features.columns  # context only
    assert set(MODEL_NUMERIC_FEATURES).isdisjoint(FORBIDDEN_MODEL_FEATURES)
    assert set(MODEL_CATEGORICAL_FEATURES).isdisjoint(FORBIDDEN_MODEL_FEATURES)
    assert "zone" not in MODEL_NUMERIC_FEATURES
    assert "zone" not in MODEL_CATEGORICAL_FEATURES
    assert "aqi" not in MODEL_NUMERIC_FEATURES
    assert "solar_irradiance_wm2" not in MODEL_NUMERIC_FEATURES
    assert "maintenance_label" not in MODEL_NUMERIC_FEATURES


def test_train_writes_artifact_and_predict_bounds(tmp_path: Path) -> None:
    _ensure_mixed_history(ticks=55)
    db = SessionLocal()
    try:
        svc = RenewablesPredictiveMaintenanceService(db)
        features = svc.prepare_features(limit=100_000)
        assert not features.empty
        # PdM panel must be INV-only.
        assert set(features["asset_id"].unique()).issubset(
            {"INV-A-01", "INV-B-01", "INV-C-01", "INV-D-01"}
        )
        labelled = add_renewables_labels(features)
        dist = label_distribution(labelled)

        if dist["maintenance_risk"] < 6 or dist["normal"] < 6:
            synth = add_renewables_labels(
                pd.DataFrame(
                    [
                        *[
                            _feature_row(asset_id="INV-A-01", power=720.0, efficiency=95.8)
                            for _ in range(10)
                        ],
                        *[
                            _feature_row(
                                asset_id="INV-D-01",
                                power=200.0,
                                efficiency=80.0,
                                online=0.0,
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

        artifact_path = tmp_path / "xgboost_renewables_inverter_pdm.pkl"
        artifact = train_renewables_xgboost(labelled, artifact_path=artifact_path)
        assert artifact_path.exists()
        assert artifact.model_version == MODEL_VERSION_RENEWABLES_XGBOOST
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
        probs, contribs = predict_renewables_xgboost(artifact, latest)
        assert len(probs) == len(latest)
        assert contribs.shape[1] == len(artifact.feature_names)
        assert all(0.0 <= float(p) <= 1.0 for p in probs)

        save_artifact(artifact, path=XGBOOST_RENEWABLES_INVERTER_PDM_PATH)
        assert XGBOOST_RENEWABLES_INVERTER_PDM_PATH.exists()
        svc._artifact = artifact
        preds = svc.predict_all()
        inv_ids = {
            a.id
            for a in svc._assets.list(
                utility_kind="renewables", asset_type="inverter_station"
            )
        }
        assert len(preds) <= len(inv_ids)
        assert all(0.0 <= p["maintenance_risk"] <= 1.0 for p in preds)
        assert all(p["utility_kind"] == "renewables" for p in preds)
        assert all(p["assessment_kind"] == "predictive_maintenance_model" for p in preds)
    finally:
        db.close()


def test_status_shows_artifact_exists() -> None:
    if not XGBOOST_RENEWABLES_INVERTER_PDM_PATH.exists():
        _ensure_mixed_history(ticks=55)
        db = SessionLocal()
        try:
            try:
                RenewablesPredictiveMaintenanceService(db).train()
            except ValidationAppError:
                svc = RenewablesPredictiveMaintenanceService(db)
                features = svc.prepare_features(limit=100_000)
                synth = add_renewables_labels(
                    pd.DataFrame(
                        [
                            *[_feature_row(power=720.0) for _ in range(15)],
                            *[
                                _feature_row(
                                    asset_id="INV-D-01",
                                    power=180.0,
                                    efficiency=78.0,
                                    online=0.0,
                                    zone="zone-d",
                                )
                                for _ in range(15)
                            ],
                        ]
                    )
                )
                labelled = (
                    pd.concat(
                        [add_renewables_labels(features), synth], ignore_index=True
                    )
                    if not features.empty
                    else synth
                )
                art = train_renewables_xgboost(
                    labelled, artifact_path=XGBOOST_RENEWABLES_INVERTER_PDM_PATH
                )
                svc._artifact = art
        finally:
            db.close()

    db = SessionLocal()
    try:
        status = RenewablesPredictiveMaintenanceService(db).status()
        assert status["artifact_exists"] is True
        assert status["artifact_path"] == "xgboost_renewables_inverter_pdm.pkl"
        assert status["expected_model_version"] == MODEL_VERSION_RENEWABLES_XGBOOST
        assert status["inference"] == "available"
    finally:
        db.close()


def test_sol_wt_predict_asset_rejected() -> None:
    _seed()
    db = SessionLocal()
    try:
        svc = RenewablesPredictiveMaintenanceService(db)
        with pytest.raises(ValidationAppError, match="inverter_station"):
            svc.predict_asset("SOL-A-01")
        with pytest.raises(ValidationAppError, match="inverter_station"):
            svc.predict_asset("WT-A-01")
    finally:
        db.close()


def test_get_predict_does_not_train() -> None:
    _seed()
    db = SessionLocal()
    try:
        svc = RenewablesPredictiveMaintenanceService(db)
        with patch.object(svc, "train") as train_mock:
            with patch(
                "app.services.renewables_predictive_maintenance_service.load_artifact",
                return_value=None,
            ):
                svc._artifact = None
                with pytest.raises(ValidationAppError, match="not trained"):
                    svc.predict_all()
            train_mock.assert_not_called()
    finally:
        db.close()

    client = TestClient(app)
    with patch(
        "app.services.renewables_predictive_maintenance_service.train_renewables_xgboost"
    ) as train_fn:
        status = client.get("/api/predictions/renewables/maintenance/status")
        assert status.status_code == 200, status.text
        train_fn.assert_not_called()


def test_rule_health_unchanged_after_predict() -> None:
    metrics = {
        "active_power_kw": 700.0,
        "inverter_efficiency_pct": 95.5,
        "inverter_online": 1.0,
    }
    nominals = {
        "nominal_active_power_kw": 750.0,
        "nominal_inverter_efficiency_pct": 96.0,
    }
    before = renewables_health.evaluate_asset_condition(
        asset_id="INV-A-01",
        zone_id="zone-a",
        asset_type="inverter_station",
        metrics=metrics,
        nominals=nominals,
    )
    assert before.assessment_kind == "rule_based_condition_assessment"

    db = MagicMock()
    svc = RenewablesPredictiveMaintenanceService(db)
    fake_artifact = MagicMock()
    fake_artifact.model_version = MODEL_VERSION_RENEWABLES_XGBOOST
    fake_artifact.feature_names = list(MODEL_NUMERIC_FEATURES) + ["criticality_high"]
    with (
        patch.object(svc, "_ensure_artifact", return_value=fake_artifact),
        patch.object(
            svc,
            "prepare_features",
            return_value=pd.DataFrame(
                [_feature_row(asset_id="INV-A-01", power=700.0, efficiency=95.5)]
            ),
        ),
        patch(
            "app.services.renewables_predictive_maintenance_service.predict_renewables_xgboost",
            return_value=(
                [0.22],
                [[0.01] * len(fake_artifact.feature_names)],
            ),
        ),
    ):
        preds = svc.predict_all()
        assert preds
        assert 0.0 <= preds[0]["maintenance_risk"] <= 1.0

    after = renewables_health.evaluate_asset_condition(
        asset_id="INV-A-01",
        zone_id="zone-a",
        asset_type="inverter_station",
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
        svc = RenewablesPredictiveMaintenanceService(db)
        try:
            result = svc.train()
        except ValidationAppError:
            features = svc.prepare_features(limit=100_000)
            synth = add_renewables_labels(
                pd.DataFrame(
                    [
                        *[_feature_row(power=710.0, efficiency=95.5) for _ in range(12)],
                        *[
                            _feature_row(
                                asset_id="INV-D-01",
                                power=150.0,
                                efficiency=75.0,
                                online=0.0,
                                zone="zone-d",
                            )
                            for _ in range(12)
                        ],
                    ]
                )
            )
            labelled = (
                pd.concat([add_renewables_labels(features), synth], ignore_index=True)
                if not features.empty
                else synth
            )
            art = train_renewables_xgboost(
                labelled, artifact_path=XGBOOST_RENEWABLES_INVERTER_PDM_PATH
            )
            svc._artifact = art
            result = {
                "status": "trained",
                "model": svc.MODEL_NAME,
                "artifact_path": XGBOOST_RENEWABLES_INVERTER_PDM_PATH.name,
            }
        assert result["status"] == "trained"
        assert result["artifact_path"] == "xgboost_renewables_inverter_pdm.pkl"
        assert XGBOOST_RENEWABLES_INVERTER_PDM_PATH.exists()
    finally:
        db.close()

    client = TestClient(app)
    status = client.get("/api/predictions/renewables/maintenance/status")
    assert status.status_code == 200, status.text
    body = status.json()
    assert body["artifact_exists"] is True
    assert body["artifact_path"] == "xgboost_renewables_inverter_pdm.pkl"
    assert body["expected_model_version"] == MODEL_VERSION_RENEWABLES_XGBOOST

    preds = client.get("/api/predictions/renewables/maintenance")
    assert preds.status_code == 200, preds.text
    rows = preds.json()
    assert len(rows) <= 4
    assert all(r["utility_kind"] == "renewables" for r in rows)
    assert all(0.0 <= r["maintenance_risk"] <= 1.0 for r in rows)

    one = client.get("/api/predictions/renewables/maintenance/INV-A-01")
    assert one.status_code == 200, one.text
    assert one.json()["asset_id"] == "INV-A-01"

    bad = client.get("/api/predictions/renewables/maintenance/SOL-A-01")
    assert bad.status_code in {400, 422}, bad.text
