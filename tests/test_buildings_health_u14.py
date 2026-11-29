"""U1.4 — Buildings rule-based health / condition assessment."""

from __future__ import annotations

from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Alert, Asset
from app.services.buildings_service import BuildingsService
from app.simulator.buildings.asset_simulator import BuildingsAssetSimulator
from app.simulator.buildings.scenarios import BuildingsScenarioMode
from app.utilities.buildings import health as buildings_health


def _admin_nominals() -> dict[str, float]:
    return {"nominal_space_temp_c": 24.0, "nominal_power_draw_kw": 45.0}


def _hvac_nominals() -> dict[str, float]:
    return {
        "nominal_space_temp_c": 22.0,
        "nominal_hvac_load_pct": 55.0,
        "nominal_power_draw_kw": 120.0,
    }


def _healthy_admin() -> dict[str, float]:
    return {
        "space_temp_c": 24.0,
        "power_draw_kw": 45.0,
        "service_up": 1.0,
    }


def _healthy_hvac() -> dict[str, float]:
    return {
        "space_temp_c": 22.0,
        "hvac_load_pct": 55.0,
        "power_draw_kw": 120.0,
    }


def _healthy_fire() -> dict[str, float]:
    return {"fire_panel_ok": 1.0, "power_draw_kw": 2.5}


def test_healthy_admin_block() -> None:
    result = buildings_health.evaluate_asset_condition(
        asset_id="ADM-A-01",
        zone_id="zone-a",
        asset_type="admin_block",
        metrics=_healthy_admin(),
        nominals=_admin_nominals(),
    )
    assert result.condition == "healthy"
    assert result.alert_codes == []
    assert result.utility_kind == "buildings"
    assert result.assessment_kind == "rule_based_condition_assessment"
    assert result.health_score >= 90.0
    assert "ml" not in result.assessment_kind.lower()


def test_healthy_hvac_plant() -> None:
    result = buildings_health.evaluate_asset_condition(
        asset_id="HVAC-A-01",
        zone_id="zone-a",
        asset_type="hvac_plant",
        metrics=_healthy_hvac(),
        nominals=_hvac_nominals(),
    )
    assert result.condition == "healthy"
    assert result.alert_codes == []
    assert result.health_score >= 90.0


def test_fire_panel_fault_critical() -> None:
    result = buildings_health.evaluate_asset_condition(
        asset_id="FIRE-A-01",
        zone_id="zone-a",
        asset_type="fire_system",
        metrics={**_healthy_fire(), "fire_panel_ok": 0.0},
        nominals={"nominal_power_draw_kw": 2.5},
    )
    assert result.condition == "critical"
    assert "fire_panel_fault" in result.alert_codes


def test_service_down_unavailable() -> None:
    result = buildings_health.evaluate_asset_condition(
        asset_id="ADM-A-01",
        zone_id="zone-a",
        asset_type="admin_block",
        metrics={**_healthy_admin(), "service_up": 0.0},
        nominals=_admin_nominals(),
    )
    assert result.condition == "unavailable"
    assert "service_down" in result.alert_codes


def test_service_down_dominates_high_temp() -> None:
    result = buildings_health.evaluate_asset_condition(
        asset_id="ADM-A-01",
        zone_id="zone-a",
        asset_type="admin_block",
        metrics={
            "space_temp_c": 42.0,
            "power_draw_kw": 45.0,
            "service_up": 0.0,
        },
        nominals=_admin_nominals(),
    )
    assert result.condition == "unavailable"
    assert "space_temp_critical" in result.alert_codes


def test_space_temp_warning_high_critical() -> None:
    warn = buildings_health.evaluate_asset_condition(
        asset_id="HVAC-A-01",
        zone_id="zone-a",
        asset_type="hvac_plant",
        metrics={**_healthy_hvac(), "space_temp_c": 32.0},
        nominals=_hvac_nominals(),
    )
    assert warn.condition == "warning"
    assert "space_temp_elevated" in warn.alert_codes

    high = buildings_health.evaluate_asset_condition(
        asset_id="HVAC-A-01",
        zone_id="zone-a",
        asset_type="hvac_plant",
        metrics={**_healthy_hvac(), "space_temp_c": 36.0},
        nominals=_hvac_nominals(),
    )
    assert high.condition == "high_risk"
    assert "space_temp_high" in high.alert_codes

    crit = buildings_health.evaluate_asset_condition(
        asset_id="HVAC-A-01",
        zone_id="zone-a",
        asset_type="hvac_plant",
        metrics={**_healthy_hvac(), "space_temp_c": 40.0},
        nominals=_hvac_nominals(),
    )
    assert crit.condition == "critical"
    assert "space_temp_critical" in crit.alert_codes


def test_hvac_load_and_power_bands() -> None:
    load_high = buildings_health.evaluate_asset_condition(
        asset_id="HVAC-A-01",
        zone_id="zone-a",
        asset_type="hvac_plant",
        metrics={**_healthy_hvac(), "hvac_load_pct": 88.0},
        nominals=_hvac_nominals(),
    )
    assert load_high.condition == "high_risk"
    assert "hvac_load_high" in load_high.alert_codes

    power_warn = buildings_health.evaluate_asset_condition(
        asset_id="HVAC-A-01",
        zone_id="zone-a",
        asset_type="hvac_plant",
        metrics={**_healthy_hvac(), "power_draw_kw": 120.0 * 1.15},
        nominals=_hvac_nominals(),
    )
    assert power_warn.condition == "warning"
    assert "power_draw_elevated" in power_warn.alert_codes


def test_zone_id_not_used_as_decision_input() -> None:
    metrics = {**_healthy_hvac(), "space_temp_c": 36.0}
    nominals = _hvac_nominals()
    a = buildings_health.evaluate_asset_condition(
        asset_id="HVAC-A-01",
        zone_id="zone-a",
        asset_type="hvac_plant",
        metrics=metrics,
        nominals=nominals,
    )
    d = buildings_health.evaluate_asset_condition(
        asset_id="HVAC-D-01",
        zone_id="zone-d",
        asset_type="hvac_plant",
        metrics=metrics,
        nominals=nominals,
    )
    assert a.condition == d.condition == "high_risk"
    assert a.alert_codes == d.alert_codes


def test_sim_tick_updates_asset_health_condition() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = BuildingsAssetSimulator(db, seed=42, mode=BuildingsScenarioMode.NORMAL)
        for _ in range(3):
            sim.persist_tick()

        assets = db.query(Asset).filter(Asset.utility_kind == "buildings").all()
        assert len(assets) == 16
        for asset in assets:
            profile = dict(asset.profile or {})
            assert profile.get("assessment_kind") == "rule_based_condition_assessment"
            assert profile.get("condition") in {
                "healthy",
                "warning",
                "high_risk",
                "critical",
                "unavailable",
            }
            assert isinstance(asset.health, float)
            assert 0.0 <= float(asset.health) <= 100.0
            assert "condition_alert_codes" in profile
        # U1.5 may open/resolve alerts via set-diff; this test only requires condition sync.
        assert Alert is not None
    finally:
        db.close()


def test_service_evaluate_condition_persists_profile() -> None:
    seed_all()
    db = SessionLocal()
    try:
        from datetime import datetime, timezone

        from app.api.schemas.telemetry import TelemetryEnvelope
        from app.domain.models import Telemetry
        from app.services.telemetry_service import TelemetryService

        # Clear shared-DB history so injected fault is the latest series value.
        db.query(Telemetry).filter(
            Telemetry.sensor_id == "SNS-FIRE-A-01-fire_panel_ok"
        ).delete(synchronize_session=False)
        db.commit()

        svc = TelemetryService(db)
        svc.persist_envelope(
            asset_id="FIRE-A-01",
            metric_key="fire_panel_ok",
            envelope=TelemetryEnvelope(
                value=0.0,
                unit="0-1",
                quality="good",
                metric_key="fire_panel_ok",
                recorded_at=datetime.now(timezone.utc),
            ),
            utility_kind="buildings",
            commit=True,
            evaluate_buildings=True,
        )

        asset = db.get(Asset, "FIRE-A-01")
        assert asset is not None
        assert dict(asset.profile or {}).get("condition") == "critical"
        assert "fire_panel_fault" in (
            dict(asset.profile or {}).get("condition_alert_codes") or []
        )
        assert BuildingsService is not None  # façade still importable
    finally:
        db.close()
