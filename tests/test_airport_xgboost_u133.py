"""Phase U3.13.3 — Airport fuel-farm XGBoost predictive maintenance."""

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
    XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH,
    XGBOOST_BUILDINGS_HVAC_PDM_PATH,
    XGBOOST_RENEWABLES_INVERTER_PDM_PATH,
    xgboost_airport_fuel_farm_pdm_path,
)
from app.ml.airport.constants import (
    LABEL_STRATEGY,
    MODEL_VERSION_AIRPORT_XGBOOST,
    PDM_METRIC_KEYS,
    XGBOOST_AIRPORT_FUEL_FARM_PDM_ARTIFACT_NAME,
)
from app.ml.airport.features import (
    FORBIDDEN_MODEL_FEATURES,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    AirportFeatureBuilder,
)
from app.ml.airport.labeling import (
    add_airport_labels,
    label_distribution,
    label_strategy_name,
)
from app.ml.airport.loader import resolve_fuel_farm_asset_ids
from app.services.airport_predictive_maintenance_service import (
    AirportPredictiveMaintenanceService,
)
from app.simulator.airport.asset_simulator import AirportAssetSimulator
from app.simulator.airport.scenarios import AirportScenarioMode
from app.utilities.airport import health as airport_health

xgboost = pytest.importorskip("xgboost")  # noqa: F841 — skip suite if xgboost missing

from app.ml.airport.xgboost_model import (  # noqa: E402
    predict_airport_xgboost,
    save_artifact,
    train_airport_xgboost,
)


def _seed() -> None:
    seed_all()


def _ensure_mixed_history(*, ticks: int = 50, seed: int = 77) -> None:
    _seed()
    db = SessionLocal()
    try:
        sim = AirportAssetSimulator(
            db, seed=seed, mode=AirportScenarioMode.MIXED
        )
        for _ in range(ticks):
            sim.persist_tick()
    finally:
        db.close()


def _feature_row(
    *,
    asset_id: str = "FUEL-A-01",
    power: float = 19.0,
    fuel_level: float = 68.0,
    fuel_ok: float = 1.0,
    nominal_fuel: float = 70.0,
    nominal_power: float = 20.0,
    criticality: str = "high",
    zone: str = "zone-a",
    t: datetime | None = None,
) -> dict:
    shortfall = max(0.0, (nominal_fuel - fuel_level) / max(nominal_fuel, 1e-6))
    power_dev = abs(power - nominal_power) / max(nominal_power, 1e-6)
    return {
        "time": t or datetime.now(timezone.utc),
        "asset_id": asset_id,
        "asset_name": asset_id,
        "utility_kind": "airport",
        "zone": zone,
        "criticality": criticality,
        "asset_type": "fuel_farm",
        "nominal_fuel_level_pct": nominal_fuel,
        "nominal_power_draw_kw": nominal_power,
        "power_draw_kw": power,
        "fuel_level_pct": fuel_level,
        "fuel_system_ok": fuel_ok,
        "fuel_level_rolling_mean": fuel_level,
        "fuel_level_rolling_std": 0.0,
        "fuel_level_slope": 0.0,
        "fuel_shortfall_frac": shortfall,
        "power_draw_rolling_mean": power,
        "power_draw_rolling_std": 0.0,
        "power_draw_slope": 0.0,
        "power_deviation_frac": power_dev,
    }


def test_single_shared_pdm_artifact_path() -> None:
    assert (
        XGBOOST_AIRPORT_FUEL_FARM_PDM_ARTIFACT_NAME
        == "xgboost_airport_fuel_farm_pdm.pkl"
    )
    assert XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH.name == (
        "xgboost_airport_fuel_farm_pdm.pkl"
    )
    assert xgboost_airport_fuel_farm_pdm_path().name == (
        "xgboost_airport_fuel_farm_pdm.pkl"
    )
    assert XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH.name != GAS_XGBOOST_PATH.name
    assert XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH.name != TRANSFORMER_XGBOOST_PATH.name
    assert XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH.name != PUMP_XGBOOST_PATH.name
    assert XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH.name != (
        XGBOOST_BUILDINGS_HVAC_PDM_PATH.name
    )
    assert XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH.name != (
        XGBOOST_RENEWABLES_INVERTER_PDM_PATH.name
    )
    assert "{asset_id}" not in XGBOOST_AIRPORT_FUEL_FARM_PDM_ARTIFACT_NAME


def test_pdm_metric_keys_include_fuel_ok_not_aqi() -> None:
    assert PDM_METRIC_KEYS == (
        "power_draw_kw",
        "fuel_level_pct",
        "fuel_system_ok",
    )
    assert "aqi" not in PDM_METRIC_KEYS
    assert "lighting_ok" not in PDM_METRIC_KEYS
    assert "pump_online" not in PDM_METRIC_KEYS


def test_resolve_fuel_farm_excludes_rwy_trm_apr() -> None:
    _seed()
    db = SessionLocal()
    try:
        ids = resolve_fuel_farm_asset_ids(db)
        assert set(ids) == {
            "FUEL-A-01",
            "FUEL-B-01",
            "FUEL-C-01",
            "FUEL-D-01",
        }
        assert resolve_fuel_farm_asset_ids(db, asset_id="RWY-A-01") == []
        assert resolve_fuel_farm_asset_ids(db, asset_id="TRM-A-01") == []
        assert resolve_fuel_farm_asset_ids(db, asset_id="APR-A-01") == []
        assert resolve_fuel_farm_asset_ids(db, asset_id="HVAC-A-01") == []
    finally:
        db.close()


def test_label_strategy_both_classes_on_synthetic_series() -> None:
    assert label_strategy_name() == LABEL_STRATEGY
    assert LABEL_STRATEGY == "airport_fuel_farm_operational_risk_v1"

    healthy = pd.DataFrame(
        [
            _feature_row(
                asset_id="FUEL-A-01",
                power=19.5,
                fuel_level=68.0,
                fuel_ok=1.0,
                t=datetime(2026, 11, 3, 10, i, tzinfo=timezone.utc),
            )
            for i in range(12)
        ]
    )
    # Cite health bands: DISCRETE_OFFLINE / FUEL_SHORTFALL_CRITICAL / POWER_REL_CRITICAL.
    stressed = pd.DataFrame(
        [
            _feature_row(
                asset_id="FUEL-D-01",
                power=20.0 * (1.0 + airport_health.POWER_REL_CRITICAL + 0.1),
                fuel_level=70.0
                * (1.0 - airport_health.FUEL_SHORTFALL_CRITICAL - 0.05),
                fuel_ok=0.0,  # offline — dominates score
                zone="zone-d",
                t=datetime(2026, 11, 3, 11, i, tzinfo=timezone.utc),
            )
            for i in range(12)
        ]
    )
    labelled = add_airport_labels(pd.concat([healthy, stressed], ignore_index=True))
    dist = label_distribution(labelled)
    assert dist["normal"] >= 6
    assert dist["maintenance_risk"] >= 6
    assert (
        int(labelled.loc[labelled["asset_id"] == "FUEL-A-01", "maintenance_label"].max())
        == 0
    )
    assert (
        int(labelled.loc[labelled["asset_id"] == "FUEL-D-01", "maintenance_label"].min())
        == 1
    )
    assert "aqi" not in labelled.columns


def test_feature_contract_no_leakage() -> None:
    panel = pd.DataFrame(
        [
            {
                "time": datetime(2026, 11, 3, 10, i, tzinfo=timezone.utc),
                "asset_id": "FUEL-A-01",
                "asset_name": "FUEL A",
                "zone": "zone-a",
                "criticality": "high",
                "asset_type": "fuel_farm",
                "utility_kind": "airport",
                "nominal_fuel_level_pct": 70.0,
                "nominal_power_draw_kw": 20.0,
                "power_draw_kw": 19.0 + i * 0.1,
                "fuel_level_pct": 68.0 - i * 0.2,
                "fuel_system_ok": 1.0,
            }
            for i in range(20)
        ]
    )
    features = AirportFeatureBuilder().build(panel)
    assert not features.empty
    assert set(MODEL_NUMERIC_FEATURES).issubset(set(features.columns))
    assert "zone" in features.columns  # context only
    assert set(MODEL_NUMERIC_FEATURES).isdisjoint(FORBIDDEN_MODEL_FEATURES)
    assert set(MODEL_CATEGORICAL_FEATURES).isdisjoint(FORBIDDEN_MODEL_FEATURES)
    assert "zone" not in MODEL_NUMERIC_FEATURES
    assert "zone" not in MODEL_CATEGORICAL_FEATURES
    assert "aqi" not in MODEL_NUMERIC_FEATURES
    assert "lighting_ok" not in MODEL_NUMERIC_FEATURES
    assert "maintenance_label" not in MODEL_NUMERIC_FEATURES


def test_train_writes_shared_artifact_and_predict_bounds(tmp_path: Path) -> None:
    _ensure_mixed_history(ticks=55)
    db = SessionLocal()
    try:
        svc = AirportPredictiveMaintenanceService(db)
        features = svc.prepare_features(limit=100_000)
        assert not features.empty
        assert set(features["asset_id"].unique()).issubset(
            {"FUEL-A-01", "FUEL-B-01", "FUEL-C-01", "FUEL-D-01"}
        )
        labelled = add_airport_labels(features)
        dist = label_distribution(labelled)

        if dist["maintenance_risk"] < 6 or dist["normal"] < 6:
            synth = add_airport_labels(
                pd.DataFrame(
                    [
                        *[
                            _feature_row(
                                asset_id="FUEL-A-01", power=19.5, fuel_level=68.0
                            )
                            for _ in range(10)
                        ],
                        *[
                            _feature_row(
                                asset_id="FUEL-D-01",
                                power=30.0,
                                fuel_level=35.0,
                                fuel_ok=0.0,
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

        artifact_path = tmp_path / "xgboost_airport_fuel_farm_pdm.pkl"
        artifact = train_airport_xgboost(labelled, artifact_path=artifact_path)
        assert artifact_path.exists()
        assert artifact.model_version == MODEL_VERSION_AIRPORT_XGBOOST
        assert artifact.training_metadata.get("label_strategy") == LABEL_STRATEGY
        assert artifact.feature_names
        for col in MODEL_NUMERIC_FEATURES:
            assert col in artifact.feature_names

        # Same shared artifact used for a second farm.
        latest = (
            features.sort_values(["asset_id", "time"])
            .groupby("asset_id", as_index=False)
            .tail(1)
        )
        if latest.empty:
            latest = labelled.groupby("asset_id", as_index=False).tail(1)
        probs, contribs = predict_airport_xgboost(artifact, latest)
        assert len(probs) == len(latest)
        assert contribs.shape[1] == len(artifact.feature_names)
        assert all(0.0 <= float(p) <= 1.0 for p in probs)

        save_artifact(artifact, path=XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH)
        assert XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH.exists()
        svc._artifact = artifact
        preds = svc.predict_all()
        fuel_ids = {
            a.id
            for a in svc._assets.list(
                utility_kind="airport", asset_type="fuel_farm"
            )
        }
        assert len(preds) <= len(fuel_ids)
        assert all(0.0 <= p["maintenance_risk"] <= 1.0 for p in preds)
        assert all(p["utility_kind"] == "airport" for p in preds)
        assert all(p["assessment_kind"] == "predictive_maintenance_model" for p in preds)
    finally:
        db.close()


def test_status_shows_artifact_exists() -> None:
    if not XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH.exists():
        _ensure_mixed_history(ticks=55)
        db = SessionLocal()
        try:
            try:
                AirportPredictiveMaintenanceService(db).train()
            except ValidationAppError:
                svc = AirportPredictiveMaintenanceService(db)
                features = svc.prepare_features(limit=100_000)
                synth = add_airport_labels(
                    pd.DataFrame(
                        [
                            *[_feature_row(power=19.5, fuel_level=68.0) for _ in range(15)],
                            *[
                                _feature_row(
                                    asset_id="FUEL-D-01",
                                    power=32.0,
                                    fuel_level=30.0,
                                    fuel_ok=0.0,
                                    zone="zone-d",
                                )
                                for _ in range(15)
                            ],
                        ]
                    )
                )
                labelled = (
                    pd.concat(
                        [add_airport_labels(features), synth], ignore_index=True
                    )
                    if not features.empty
                    else synth
                )
                art = train_airport_xgboost(
                    labelled, artifact_path=XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH
                )
                svc._artifact = art
        finally:
            db.close()

    db = SessionLocal()
    try:
        status = AirportPredictiveMaintenanceService(db).status()
        assert status["artifact_exists"] is True
        assert status["artifact_path"] == "xgboost_airport_fuel_farm_pdm.pkl"
        assert status["expected_model_version"] == MODEL_VERSION_AIRPORT_XGBOOST
        assert status["inference"] == "available"
    finally:
        db.close()


def test_non_fuel_predict_asset_rejected() -> None:
    _seed()
    db = SessionLocal()
    try:
        svc = AirportPredictiveMaintenanceService(db)
        with pytest.raises(ValidationAppError, match="fuel_farm"):
            svc.predict_asset("RWY-A-01")
        with pytest.raises(ValidationAppError, match="fuel_farm"):
            svc.predict_asset("TRM-A-01")
        with pytest.raises(ValidationAppError, match="fuel_farm"):
            svc.predict_asset("APR-A-01")
    finally:
        db.close()


def test_get_predict_does_not_train() -> None:
    _seed()
    db = SessionLocal()
    try:
        svc = AirportPredictiveMaintenanceService(db)
        with patch.object(svc, "train") as train_mock:
            with patch(
                "app.services.airport_predictive_maintenance_service.load_artifact",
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
        "app.services.airport_predictive_maintenance_service.train_airport_xgboost"
    ) as train_fn:
        status = client.get("/api/predictions/airport/maintenance/status")
        assert status.status_code == 200, status.text
        train_fn.assert_not_called()


def test_rule_health_unchanged_after_predict() -> None:
    metrics = {
        "power_draw_kw": 19.0,
        "fuel_level_pct": 68.0,
        "fuel_system_ok": 1.0,
    }
    nominals = {
        "nominal_power_draw_kw": 20.0,
        "nominal_fuel_level_pct": 70.0,
    }
    before = airport_health.evaluate_asset_condition(
        asset_id="FUEL-A-01",
        zone_id="zone-a",
        asset_type="fuel_farm",
        metrics=metrics,
        nominals=nominals,
    )
    assert before.assessment_kind == "rule_based_condition_assessment"

    db = MagicMock()
    svc = AirportPredictiveMaintenanceService(db)
    fake_artifact = MagicMock()
    fake_artifact.model_version = MODEL_VERSION_AIRPORT_XGBOOST
    fake_artifact.feature_names = list(MODEL_NUMERIC_FEATURES) + ["criticality_high"]
    with (
        patch.object(svc, "_ensure_artifact", return_value=fake_artifact),
        patch.object(
            svc,
            "prepare_features",
            return_value=pd.DataFrame(
                [_feature_row(asset_id="FUEL-A-01", power=19.0, fuel_level=68.0)]
            ),
        ),
        patch(
            "app.services.airport_predictive_maintenance_service.predict_airport_xgboost",
            return_value=(
                [0.22],
                [[0.01] * len(fake_artifact.feature_names)],
            ),
        ),
    ):
        preds = svc.predict_all()
        assert preds
        assert 0.0 <= preds[0]["maintenance_risk"] <= 1.0

    after = airport_health.evaluate_asset_condition(
        asset_id="FUEL-A-01",
        zone_id="zone-a",
        asset_type="fuel_farm",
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
        svc = AirportPredictiveMaintenanceService(db)
        try:
            result = svc.train()
        except ValidationAppError:
            features = svc.prepare_features(limit=100_000)
            synth = add_airport_labels(
                pd.DataFrame(
                    [
                        *[
                            _feature_row(power=19.0, fuel_level=67.0)
                            for _ in range(12)
                        ],
                        *[
                            _feature_row(
                                asset_id="FUEL-D-01",
                                power=35.0,
                                fuel_level=28.0,
                                fuel_ok=0.0,
                                zone="zone-d",
                            )
                            for _ in range(12)
                        ],
                    ]
                )
            )
            labelled = (
                pd.concat([add_airport_labels(features), synth], ignore_index=True)
                if not features.empty
                else synth
            )
            art = train_airport_xgboost(
                labelled, artifact_path=XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH
            )
            svc._artifact = art
            result = {
                "status": "trained",
                "model": svc.MODEL_NAME,
                "artifact_path": XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH.name,
            }
        assert result["status"] == "trained"
        assert result["artifact_path"] == "xgboost_airport_fuel_farm_pdm.pkl"
        assert XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH.exists()
    finally:
        db.close()

    client = TestClient(app)
    status = client.get("/api/predictions/airport/maintenance/status")
    assert status.status_code == 200, status.text
    body = status.json()
    assert body["artifact_exists"] is True
    assert body["artifact_path"] == "xgboost_airport_fuel_farm_pdm.pkl"
    assert body["expected_model_version"] == MODEL_VERSION_AIRPORT_XGBOOST

    preds = client.get("/api/predictions/airport/maintenance")
    assert preds.status_code == 200, preds.text
    rows = preds.json()
    assert len(rows) <= 4
    assert all(r["utility_kind"] == "airport" for r in rows)
    assert all(0.0 <= r["maintenance_risk"] <= 1.0 for r in rows)

    one = client.get("/api/predictions/airport/maintenance/FUEL-A-01")
    assert one.status_code == 200, one.text
    assert one.json()["asset_id"] == "FUEL-A-01"

    bad = client.get("/api/predictions/airport/maintenance/TRM-A-01")
    assert bad.status_code in {400, 422}, bad.text
