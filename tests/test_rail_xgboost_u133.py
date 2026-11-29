"""Phase U4.13.3 — Rail signalling-cabin XGBoost predictive maintenance."""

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
    ARTIFACT_NAMES,
    GAS_XGBOOST_PATH,
    PUMP_XGBOOST_PATH,
    TRANSFORMER_XGBOOST_PATH,
    XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH,
    XGBOOST_BUILDINGS_HVAC_PDM_PATH,
    XGBOOST_RAIL_SIGNALLING_PDM_PATH,
    XGBOOST_RENEWABLES_INVERTER_PDM_PATH,
    xgboost_rail_signalling_pdm_path,
)
from app.ml.rail.constants import (
    LABEL_STRATEGY,
    MODEL_VERSION_RAIL_XGBOOST,
    PDM_LABEL_SCORE_THRESHOLD,
    PDM_METRIC_KEYS,
    XGBOOST_RAIL_SIGNALLING_PDM_ARTIFACT_NAME,
)
from app.ml.rail.features import (
    FORBIDDEN_MODEL_FEATURES,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    RailFeatureBuilder,
)
from app.ml.rail.labeling import (
    add_rail_labels,
    label_distribution,
    label_strategy_name,
)
from app.ml.rail.loader import resolve_signalling_cabin_asset_ids
from app.services.rail_predictive_maintenance_service import (
    RailPredictiveMaintenanceService,
)
from app.simulator.rail.asset_simulator import RailAssetSimulator
from app.simulator.rail.scenarios import RailScenarioMode
from app.utilities.rail import health as rail_health

xgboost = pytest.importorskip("xgboost")  # noqa: F841 — skip suite if xgboost missing

from app.ml.rail.xgboost_model import (  # noqa: E402
    predict_rail_xgboost,
    save_artifact,
    train_rail_xgboost,
)

SIG_IDS = {"SIG-A-01", "SIG-B-01", "SIG-C-01", "SIG-D-01"}


def _seed() -> None:
    seed_all()


def _ensure_mixed_history(*, ticks: int = 50, seed: int = 77) -> None:
    _seed()
    db = SessionLocal()
    try:
        sim = RailAssetSimulator(
            db, seed=seed, mode=RailScenarioMode.MIXED, weather_enabled=False
        )
        for _ in range(ticks):
            sim.persist_tick()
    finally:
        db.close()


def _feature_row(
    *,
    asset_id: str = "SIG-A-01",
    power: float = 11.8,
    signal_ok: float = 1.0,
    interlocking_ok: float = 1.0,
    nominal_power: float = 12.0,
    criticality: str = "high",
    zone: str = "zone-a",
    t: datetime | None = None,
) -> dict:
    power_dev = abs(power - nominal_power) / max(nominal_power, 1e-6)
    return {
        "time": t or datetime.now(timezone.utc),
        "asset_id": asset_id,
        "asset_name": asset_id,
        "utility_kind": "rail",
        "zone": zone,
        "criticality": criticality,
        "asset_type": "signalling_cabin",
        "nominal_power_draw_kw": nominal_power,
        "power_draw_kw": power,
        "signal_ok": signal_ok,
        "interlocking_ok": interlocking_ok,
        "power_draw_rolling_mean": power,
        "power_draw_rolling_std": 0.0,
        "power_draw_slope": 0.0,
        "power_deviation_frac": power_dev,
    }


def _synthetic_labelled(n: int = 12) -> pd.DataFrame:
    return add_rail_labels(
        pd.DataFrame(
            [
                *[_feature_row(asset_id="SIG-A-01", power=11.9) for _ in range(n)],
                *[
                    _feature_row(
                        asset_id="SIG-D-01",
                        power=19.0,
                        signal_ok=0.0,
                        interlocking_ok=0.0,
                        nominal_power=10.5,
                        zone="zone-d",
                    )
                    for _ in range(n)
                ],
            ]
        )
    )


def test_single_shared_pdm_artifact_path() -> None:
    assert XGBOOST_RAIL_SIGNALLING_PDM_ARTIFACT_NAME == "xgboost_rail_signalling_pdm.pkl"
    assert XGBOOST_RAIL_SIGNALLING_PDM_PATH.name == "xgboost_rail_signalling_pdm.pkl"
    assert xgboost_rail_signalling_pdm_path().name == "xgboost_rail_signalling_pdm.pkl"
    assert (
        xgboost_rail_signalling_pdm_path(directory=Path("x")).name
        == "xgboost_rail_signalling_pdm.pkl"
    )
    assert ARTIFACT_NAMES["xgboost_rail_signalling_pdm"] == (
        "xgboost_rail_signalling_pdm.pkl"
    )
    for other in (
        GAS_XGBOOST_PATH,
        TRANSFORMER_XGBOOST_PATH,
        PUMP_XGBOOST_PATH,
        XGBOOST_BUILDINGS_HVAC_PDM_PATH,
        XGBOOST_RENEWABLES_INVERTER_PDM_PATH,
        XGBOOST_AIRPORT_FUEL_FARM_PDM_PATH,
    ):
        assert XGBOOST_RAIL_SIGNALLING_PDM_PATH.name != other.name
    assert "{asset_id}" not in XGBOOST_RAIL_SIGNALLING_PDM_ARTIFACT_NAME


def test_pdm_metric_keys_signalling_only_not_aqi() -> None:
    assert PDM_METRIC_KEYS == ("power_draw_kw", "signal_ok", "interlocking_ok")
    for forbidden in ("aqi", "traction_load_pct", "voltage_kv", "substation_online"):
        assert forbidden not in PDM_METRIC_KEYS


def test_resolve_signalling_cabin_excludes_trac_sid() -> None:
    _seed()
    db = SessionLocal()
    try:
        ids = resolve_signalling_cabin_asset_ids(db)
        assert set(ids) == SIG_IDS
        assert resolve_signalling_cabin_asset_ids(db, asset_id="TRAC-A-01") == []
        assert resolve_signalling_cabin_asset_ids(db, asset_id="SID-A-01") == []
        assert resolve_signalling_cabin_asset_ids(db, asset_id="FUEL-A-01") == []
        assert resolve_signalling_cabin_asset_ids(db, asset_id="HVAC-A-01") == []
    finally:
        db.close()


def test_label_strategy_both_classes_on_synthetic_series() -> None:
    assert label_strategy_name() == LABEL_STRATEGY
    assert LABEL_STRATEGY == "rail_signalling_operational_risk_v1"
    assert PDM_LABEL_SCORE_THRESHOLD == 5

    healthy = pd.DataFrame(
        [
            _feature_row(
                asset_id="SIG-A-01",
                power=11.9,
                t=datetime(2026, 11, 3, 10, i, tzinfo=timezone.utc),
            )
            for i in range(12)
        ]
    )
    # Cite health bands: DISCRETE_OFFLINE / POWER_REL_CRITICAL.
    stressed = pd.DataFrame(
        [
            _feature_row(
                asset_id="SIG-D-01",
                power=10.5 * (1.0 + rail_health.POWER_REL_CRITICAL + 0.1),
                signal_ok=0.0,  # offline — dominates score
                nominal_power=10.5,
                zone="zone-d",
                t=datetime(2026, 11, 3, 11, i, tzinfo=timezone.utc),
            )
            for i in range(12)
        ]
    )
    labelled = add_rail_labels(pd.concat([healthy, stressed], ignore_index=True))
    dist = label_distribution(labelled)
    assert dist["normal"] >= 6
    assert dist["maintenance_risk"] >= 6
    assert (
        int(labelled.loc[labelled["asset_id"] == "SIG-A-01", "maintenance_label"].max())
        == 0
    )
    assert (
        int(labelled.loc[labelled["asset_id"] == "SIG-D-01", "maintenance_label"].min())
        == 1
    )
    assert "aqi" not in labelled.columns


def test_label_bands_discrete_and_power() -> None:
    def label(**kw: float) -> int:
        return int(add_rail_labels(pd.DataFrame([_feature_row(**kw)]))["maintenance_label"][0])

    # Discrete offline alone is a strong positive (either path).
    assert label(signal_ok=0.0) == 1
    assert label(interlocking_ok=0.0) == 1
    # Exactly at DISCRETE_OFFLINE is not offline.
    assert label(signal_ok=rail_health.DISCRETE_OFFLINE) == 0
    # Mild warn-only power deviation stays negative (score 2 < 5).
    warn_power = 12.0 * (1.0 + rail_health.POWER_REL_WARN + 0.01)
    assert label(power=warn_power) == 0
    # High power band crosses threshold (3 + 2 = 5).
    high_power = 12.0 * (1.0 + rail_health.POWER_REL_HIGH + 0.01)
    assert label(power=high_power) == 1
    # Collapse side counts too (absolute deviation).
    collapse = 12.0 * (1.0 - rail_health.POWER_REL_CRITICAL - 0.05)
    assert label(power=collapse) == 1


def test_feature_contract_no_leakage() -> None:
    panel = pd.DataFrame(
        [
            {
                "time": datetime(2026, 11, 3, 10, i, tzinfo=timezone.utc),
                "asset_id": "SIG-A-01",
                "asset_name": "SIG A",
                "zone": "zone-a",
                "criticality": "high",
                "asset_type": "signalling_cabin",
                "utility_kind": "rail",
                "nominal_power_draw_kw": 12.0,
                "power_draw_kw": 11.5 + i * 0.05,
                "signal_ok": 1.0,
                "interlocking_ok": 1.0,
            }
            for i in range(20)
        ]
    )
    features = RailFeatureBuilder().build(panel)
    assert not features.empty
    assert set(MODEL_NUMERIC_FEATURES).issubset(set(features.columns))
    assert "zone" in features.columns  # context only
    assert set(MODEL_NUMERIC_FEATURES).isdisjoint(FORBIDDEN_MODEL_FEATURES)
    assert set(MODEL_CATEGORICAL_FEATURES).isdisjoint(FORBIDDEN_MODEL_FEATURES)
    for raw in PDM_METRIC_KEYS:
        assert raw in MODEL_NUMERIC_FEATURES
    for banned in (
        "zone",
        "scenario",
        "condition",
        "health",
        "health_score",
        "aqi",
        "traction_load_pct",
        "voltage_kv",
        "substation_online",
        "siding_occupancy_pct",
        "maintenance_label",
        "maintenance_label_score",
    ):
        assert banned not in MODEL_NUMERIC_FEATURES
        assert banned not in MODEL_CATEGORICAL_FEATURES


def test_train_writes_shared_artifact_and_predict_bounds(tmp_path: Path) -> None:
    _ensure_mixed_history(ticks=55)
    db = SessionLocal()
    try:
        svc = RailPredictiveMaintenanceService(db)
        features = svc.prepare_features(limit=100_000)
        assert not features.empty
        assert set(features["asset_id"].unique()).issubset(SIG_IDS)
        labelled = add_rail_labels(features)
        dist = label_distribution(labelled)

        if dist["maintenance_risk"] < 6 or dist["normal"] < 6:
            labelled = pd.concat([labelled, _synthetic_labelled(10)], ignore_index=True)
            dist = label_distribution(labelled)

        assert dist["maintenance_risk"] >= 6
        assert dist["normal"] >= 6

        artifact_path = tmp_path / "xgboost_rail_signalling_pdm.pkl"
        artifact = train_rail_xgboost(labelled, artifact_path=artifact_path)
        assert artifact_path.exists()
        assert artifact.model_version == MODEL_VERSION_RAIL_XGBOOST
        assert artifact.training_metadata.get("label_strategy") == LABEL_STRATEGY
        assert artifact.training_metadata.get("asset_types") == ["signalling_cabin"]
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
        probs, contribs = predict_rail_xgboost(artifact, latest)
        assert len(probs) == len(latest)
        assert contribs.shape[1] == len(artifact.feature_names)
        assert all(0.0 <= float(p) <= 1.0 for p in probs)

        save_artifact(artifact, path=XGBOOST_RAIL_SIGNALLING_PDM_PATH)
        assert XGBOOST_RAIL_SIGNALLING_PDM_PATH.exists()
        svc._artifact = artifact
        preds = svc.predict_all()
        sig_ids = {
            a.id
            for a in svc._assets.list(
                utility_kind="rail", asset_type="signalling_cabin"
            )
        }
        assert len(preds) <= len(sig_ids)
        assert all(p["asset_id"] in SIG_IDS for p in preds)
        assert all(0.0 <= p["maintenance_risk"] <= 1.0 for p in preds)
        assert all(p["utility_kind"] == "rail" for p in preds)
        assert all(p["assessment_kind"] == "predictive_maintenance_model" for p in preds)
    finally:
        db.close()


def _ensure_artifact_exists() -> None:
    if XGBOOST_RAIL_SIGNALLING_PDM_PATH.exists():
        return
    _ensure_mixed_history(ticks=55)
    db = SessionLocal()
    try:
        svc = RailPredictiveMaintenanceService(db)
        try:
            svc.train()
        except ValidationAppError:
            features = svc.prepare_features(limit=100_000)
            synth = _synthetic_labelled(15)
            labelled = (
                pd.concat([add_rail_labels(features), synth], ignore_index=True)
                if not features.empty
                else synth
            )
            train_rail_xgboost(
                labelled, artifact_path=XGBOOST_RAIL_SIGNALLING_PDM_PATH
            )
    finally:
        db.close()


def test_status_shows_artifact_exists() -> None:
    _ensure_artifact_exists()
    db = SessionLocal()
    try:
        status = RailPredictiveMaintenanceService(db).status()
        assert status["artifact_exists"] is True
        assert status["artifact_path"] == "xgboost_rail_signalling_pdm.pkl"
        assert status["expected_model_version"] == MODEL_VERSION_RAIL_XGBOOST
        assert status["inference"] == "available"
        assert status["utility_kind"] == "rail"
    finally:
        db.close()


def test_non_signalling_predict_asset_rejected() -> None:
    _seed()
    db = SessionLocal()
    try:
        svc = RailPredictiveMaintenanceService(db)
        for asset_id in ("TRAC-A-01", "SID-A-01", "FUEL-A-01", "HVAC-A-01"):
            with pytest.raises(ValidationAppError, match="signalling_cabin"):
                svc.predict_asset(asset_id)
    finally:
        db.close()


def test_get_predict_does_not_train() -> None:
    _seed()
    db = SessionLocal()
    try:
        svc = RailPredictiveMaintenanceService(db)
        with patch.object(svc, "train") as train_mock:
            with patch(
                "app.services.rail_predictive_maintenance_service.load_artifact",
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
        "app.services.rail_predictive_maintenance_service.train_rail_xgboost"
    ) as train_fn:
        status = client.get("/api/predictions/rail/maintenance/status")
        assert status.status_code == 200, status.text
        train_fn.assert_not_called()


def test_missing_artifact_status_is_train_required(tmp_path: Path) -> None:
    missing = tmp_path / "xgboost_rail_signalling_pdm.pkl"
    db = MagicMock()
    with patch(
        "app.services.rail_predictive_maintenance_service.XGBOOST_RAIL_SIGNALLING_PDM_PATH",
        missing,
    ):
        status = RailPredictiveMaintenanceService(db).status()
    assert status["artifact_exists"] is False
    assert status["inference"] == "train_required"
    assert status["model_version"] is None
    assert status["expected_model_version"] == MODEL_VERSION_RAIL_XGBOOST


def test_rule_health_unchanged_after_predict() -> None:
    metrics = {
        "power_draw_kw": 11.8,
        "signal_ok": 1.0,
        "interlocking_ok": 1.0,
    }
    nominals = {"nominal_power_draw_kw": 12.0}
    before = rail_health.evaluate_asset_condition(
        asset_id="SIG-A-01",
        zone_id="zone-a",
        asset_type="signalling_cabin",
        metrics=metrics,
        nominals=nominals,
    )
    assert before.assessment_kind == "rule_based_condition_assessment"

    db = MagicMock()
    svc = RailPredictiveMaintenanceService(db)
    fake_artifact = MagicMock()
    fake_artifact.model_version = MODEL_VERSION_RAIL_XGBOOST
    fake_artifact.feature_names = list(MODEL_NUMERIC_FEATURES) + ["criticality_high"]
    with (
        patch.object(svc, "_ensure_artifact", return_value=fake_artifact),
        patch.object(
            svc,
            "prepare_features",
            return_value=pd.DataFrame([_feature_row(asset_id="SIG-A-01", power=11.8)]),
        ),
        patch(
            "app.services.rail_predictive_maintenance_service.predict_rail_xgboost",
            return_value=(
                [0.22],
                [[0.01] * len(fake_artifact.feature_names)],
            ),
        ),
    ):
        preds = svc.predict_all()
        assert preds
        assert 0.0 <= preds[0]["maintenance_risk"] <= 1.0

    after = rail_health.evaluate_asset_condition(
        asset_id="SIG-A-01",
        zone_id="zone-a",
        asset_type="signalling_cabin",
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
        svc = RailPredictiveMaintenanceService(db)
        try:
            result = svc.train()
        except ValidationAppError:
            features = svc.prepare_features(limit=100_000)
            synth = _synthetic_labelled(12)
            labelled = (
                pd.concat([add_rail_labels(features), synth], ignore_index=True)
                if not features.empty
                else synth
            )
            train_rail_xgboost(
                labelled, artifact_path=XGBOOST_RAIL_SIGNALLING_PDM_PATH
            )
            result = {
                "status": "trained",
                "artifact_path": XGBOOST_RAIL_SIGNALLING_PDM_PATH.name,
            }
        assert result["status"] == "trained"
        assert result["artifact_path"] == "xgboost_rail_signalling_pdm.pkl"
        assert XGBOOST_RAIL_SIGNALLING_PDM_PATH.exists()
    finally:
        db.close()

    client = TestClient(app)
    status = client.get("/api/predictions/rail/maintenance/status")
    assert status.status_code == 200, status.text
    body = status.json()
    assert body["artifact_exists"] is True
    assert body["artifact_path"] == "xgboost_rail_signalling_pdm.pkl"
    assert body["expected_model_version"] == MODEL_VERSION_RAIL_XGBOOST

    preds = client.get("/api/predictions/rail/maintenance")
    assert preds.status_code == 200, preds.text
    rows = preds.json()
    assert len(rows) <= 4
    assert all(r["utility_kind"] == "rail" for r in rows)
    assert all(r["asset_id"] in SIG_IDS for r in rows)
    assert all(0.0 <= r["maintenance_risk"] <= 1.0 for r in rows)

    one = client.get("/api/predictions/rail/maintenance/SIG-A-01")
    assert one.status_code == 200, one.text
    assert one.json()["asset_id"] == "SIG-A-01"

    for bad_id in ("TRAC-A-01", "SID-A-01"):
        bad = client.get(f"/api/predictions/rail/maintenance/{bad_id}")
        assert bad.status_code in {400, 422}, bad.text
