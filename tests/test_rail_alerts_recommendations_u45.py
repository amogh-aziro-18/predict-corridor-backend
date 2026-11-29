"""U4.5 — Rail alerts (set-diff) + OI telemetry + weather/env rail ops copy."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

from app.api.schemas.telemetry import TelemetryEnvelope
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.enums import AlertStatus
from app.domain.models import Alert, Asset, WorkOrder
from app.domain.repositories import AlertRepository
from app.services.operational_intelligence_service import OperationalIntelligenceService
from app.services.rail_service import RailService
from app.services.recommendation_service import (
    RecommendationService,
    _infer_recommendation_source,
)
from app.services.telemetry_service import TelemetryService
from app.services.weather_impact_service import _STATIC_METADATA_NOTE
from app.utilities.rail import health as rail_health
from app.utilities.rail.alert_producer import (
    known_rail_alert_codes,
    sync_rail_asset_alerts,
)

_HEALTH_PATH = (
    Path(__file__).resolve().parents[1] / "app" / "utilities" / "rail" / "health.py"
)

_UNITS = {
    "power_draw_kw": "kW",
    "signal_ok": "0-1",
    "interlocking_ok": "0-1",
    "traction_load_pct": "%",
    "voltage_kv": "kV",
    "substation_online": "0-1",
    "siding_occupancy_pct": "%",
}


def _seed() -> None:
    seed_all()


def _clear_rail_alerts(db, asset_id: str | None = None) -> None:
    q = db.query(Alert).filter(Alert.utility_kind == "rail")
    if asset_id:
        q = q.filter(Alert.asset_id == asset_id)
    for row in q.all():
        AlertRepository(db).delete(row)
    db.commit()


def _set_profile_and_evaluate(
    db,
    *,
    asset_id: str,
    metrics: dict[str, float],
    nominals: dict[str, float] | None = None,
) -> Asset:
    asset = db.query(Asset).filter(Asset.id == asset_id).one()
    profile = dict(asset.profile or {})
    defaults: dict[str, float] = {}
    if asset.type == "signalling_cabin":
        defaults = {"nominal_power_draw_kw": 12.0}
    elif asset.type == "traction_substation":
        defaults = {
            "nominal_power_draw_kw": 180.0,
            "nominal_traction_load_pct": 55.0,
            "nominal_voltage_kv": 25.0,
        }
    elif asset.type == "freight_siding":
        defaults = {
            "nominal_power_draw_kw": 6.0,
            "nominal_siding_occupancy_pct": 40.0,
        }
    if nominals:
        defaults.update(nominals)
    profile.update(defaults)
    profile.update(metrics)
    asset.profile = profile
    db.flush()

    from app.domain.models import Telemetry

    for metric_key in metrics:
        db.query(Telemetry).filter(
            Telemetry.sensor_id == f"SNS-{asset_id}-{metric_key}"
        ).delete(synchronize_session=False)
    db.flush()

    svc = TelemetryService(db)
    for metric_key, value in metrics.items():
        for _ in range(3):
            svc.persist_envelope(
                asset_id=asset_id,
                metric_key=metric_key,
                envelope=TelemetryEnvelope(
                    value=float(value),
                    unit=_UNITS.get(metric_key, ""),
                    quality="good",
                    metric_key=metric_key,
                ),
                utility_kind="rail",
                commit=False,
                evaluate_rail=False,
            )
    RailService(db).evaluate_condition(asset_id)
    db.commit()
    db.refresh(asset)
    return asset


def _oi_for_asset(db, asset_id: str) -> list:
    return [
        d
        for d in OperationalIntelligenceService(db).generate(
            scenario_key="normal", scenario_intensity=0.0
        )
        if d.affected_asset == asset_id and d.rule_code.startswith("rail_")
    ]


def test_fault_codes_create_open_alerts() -> None:
    _seed()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "SIG-A-01").one()
        _clear_rail_alerts(db, asset.id)
        sync_rail_asset_alerts(
            db, asset=asset, codes=["signal_offline", "power_draw_elevated"]
        )
        db.commit()
        open_alerts = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.utility_kind == "rail",
                Alert.status == AlertStatus.OPEN.value,
            )
            .all()
        )
        assert {a.alert_code for a in open_alerts} == {
            "signal_offline",
            "power_draw_elevated",
        }
        assert all(a.source == "telemetry" for a in open_alerts)
        by_code = {a.alert_code: a.severity for a in open_alerts}
        assert by_code["signal_offline"] == "critical"
        assert by_code["power_draw_elevated"] == "medium"
    finally:
        db.close()


def test_cleared_code_resolves_previous_alert() -> None:
    _seed()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "TRAC-B-01").one()
        _clear_rail_alerts(db, asset.id)
        sync_rail_asset_alerts(db, asset=asset, codes=["substation_offline"])
        db.commit()
        assert (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.alert_code == "substation_offline",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
            == 1
        )
        sync_rail_asset_alerts(db, asset=asset, codes=[])
        db.commit()
        resolved = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.alert_code == "substation_offline",
                Alert.status == AlertStatus.RESOLVED.value,
            )
            .one()
        )
        assert "cleared" in (resolved.resolve_notes or "").lower()
    finally:
        db.close()


def test_repeat_evaluation_does_not_duplicate() -> None:
    _seed()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "SID-C-01").one()
        _clear_rail_alerts(db, asset.id)
        codes = ["siding_occupancy_high", "power_draw_elevated"]
        sync_rail_asset_alerts(db, asset=asset, codes=codes)
        db.commit()
        first = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.utility_kind == "rail",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
        )
        sync_rail_asset_alerts(db, asset=asset, codes=codes)
        db.commit()
        second = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.utility_kind == "rail",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
        )
        assert first == len(codes)
        assert second == first
    finally:
        db.close()


def test_evaluate_offline_opens_alert_no_work_order() -> None:
    _seed()
    db = SessionLocal()
    try:
        before_wo = db.query(WorkOrder).count()
        _clear_rail_alerts(db, "SIG-A-01")
        asset = _set_profile_and_evaluate(
            db,
            asset_id="SIG-A-01",
            metrics={
                "power_draw_kw": 0.0,
                "signal_ok": 0.0,
                "interlocking_ok": 1.0,
            },
        )
        assert asset.profile.get("condition") == "unavailable"
        row = (
            db.query(Alert)
            .filter(
                Alert.asset_id == "SIG-A-01",
                Alert.alert_code == "signal_offline",
                Alert.status == AlertStatus.OPEN.value,
            )
            .one()
        )
        assert row.severity == "critical"
        assert db.query(WorkOrder).count() == before_wo
    finally:
        db.close()


def test_evaluate_critical_traction_opens_and_clears() -> None:
    _seed()
    db = SessionLocal()
    try:
        before_wo = db.query(WorkOrder).count()
        _clear_rail_alerts(db, "TRAC-A-01")
        asset = _set_profile_and_evaluate(
            db,
            asset_id="TRAC-A-01",
            metrics={
                "power_draw_kw": 180.0,
                "traction_load_pct": 55.0 * 1.50,
                "voltage_kv": 25.0,
                "substation_online": 1.0,
            },
        )
        assert asset.profile.get("condition") == "critical"
        assert (
            db.query(Alert)
            .filter(
                Alert.asset_id == "TRAC-A-01",
                Alert.alert_code == "traction_load_critical",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
            == 1
        )

        _set_profile_and_evaluate(
            db,
            asset_id="TRAC-A-01",
            metrics={
                "power_draw_kw": 180.0,
                "traction_load_pct": 55.0,
                "voltage_kv": 25.0,
                "substation_online": 1.0,
            },
        )
        assert (
            db.query(Alert)
            .filter(
                Alert.asset_id == "TRAC-A-01",
                Alert.alert_code == "traction_load_critical",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
            == 0
        )
        assert (
            db.query(Alert)
            .filter(
                Alert.asset_id == "TRAC-A-01",
                Alert.alert_code == "traction_load_critical",
                Alert.status == AlertStatus.RESOLVED.value,
            )
            .count()
            >= 1
        )
        assert db.query(WorkOrder).count() == before_wo
    finally:
        db.close()


def test_oi_rail_drafts_under_stress() -> None:
    _seed()
    db = SessionLocal()
    try:
        before_wo = db.query(WorkOrder).count()
        _set_profile_and_evaluate(
            db,
            asset_id="TRAC-C-01",
            metrics={
                "power_draw_kw": 195.0,
                "traction_load_pct": 62.0 * 1.50,
                "voltage_kv": 24.5,
                "substation_online": 1.0,
            },
            nominals={
                "nominal_power_draw_kw": 195.0,
                "nominal_traction_load_pct": 62.0,
                "nominal_voltage_kv": 24.5,
            },
        )
        drafts = _oi_for_asset(db, "TRAC-C-01")
        assert any(d.rule_code == "rail_traction_load_critical" for d in drafts)
        chosen = next(d for d in drafts if d.rule_code.startswith("rail_"))
        assert _infer_recommendation_source(chosen.rule_code) == "telemetry"
        assert "human-initiated" in chosen.recommendation.lower() or "operator review" in (
            chosen.recommendation.lower()
        )
        assert RecommendationService is not None
        assert db.query(WorkOrder).count() == before_wo
    finally:
        db.close()


def test_oi_signal_offline_rule() -> None:
    _seed()
    db = SessionLocal()
    try:
        _set_profile_and_evaluate(
            db,
            asset_id="SIG-C-01",
            metrics={
                "power_draw_kw": 0.0,
                "signal_ok": 0.0,
                "interlocking_ok": 1.0,
            },
        )
        drafts = _oi_for_asset(db, "SIG-C-01")
        assert any(d.rule_code == "rail_signal_offline" for d in drafts)
        assert all(not d.rule_code.startswith("rail_xgboost_") for d in drafts)
    finally:
        db.close()


def test_unavailable_not_an_alert_code() -> None:
    assert "unavailable" not in known_rail_alert_codes()
    assert "signal_offline" in known_rail_alert_codes()
    assert "traction_load_critical" in known_rail_alert_codes()
    assert "traction_load_rising" in known_rail_alert_codes()
    assert "siding_occupancy_critical" in known_rail_alert_codes()


def test_weather_env_copy_mentions_rail_ops_risk() -> None:
    """Existing weather/env rule_codes; copy mentions rail when enabled."""
    _seed()
    db = SessionLocal()
    try:
        oi = OperationalIntelligenceService(db)
        assert oi._rail_in_scope() is True

        precip_text = oi._weather_recommendation_action(
            SimpleNamespace(
                signal_type=SimpleNamespace(value="precipitation"),
                severity="high",
            ),
            "Current",
            "corridor-wide",
        )
        assert "rail ops risk" in precip_text.lower() or "signalling" in precip_text.lower()
        assert "mutate" in precip_text.lower() and "rail" in precip_text.lower()

        heat_text = oi._weather_recommendation_action(
            SimpleNamespace(
                signal_type=SimpleNamespace(value="heat"),
                severity="high",
            ),
            "Forecast",
            "zone zone-a",
        )
        assert "traction" in heat_text.lower()
        assert "rail" in heat_text.lower()

        env_text = oi._environment_recommendation_action(
            signal_type="aqi",
            severity="high",
            timing="Current",
            scope_label="corridor-wide",
            is_aqi=True,
        )
        assert "rail ops risk" in env_text.lower()
        assert "us_aqi" in env_text.lower()

        assert "Rail" in _STATIC_METADATA_NOTE

        note = oi._rail_ops_risk_note(signal_type="precipitation")
        assert "signalling" in note.lower() or "siding" in note.lower()
        assert "mutate rule-based" in note.lower()
        assert "rail" in note.lower()
    finally:
        db.close()


def test_weather_copy_keeps_existing_rule_code_identity() -> None:
    """Draft builder still uses weather_* / environment_* — not rail-weather_*."""
    _seed()
    db = SessionLocal()
    try:
        oi = OperationalIntelligenceService(db)
        text = oi._weather_recommendation_action(
            SimpleNamespace(
                signal_type=SimpleNamespace(value="precipitation"),
                severity="medium",
            ),
            "Forecast",
            "zone zone-a",
        )
        assert "rail_weather" not in text
        assert "weather_precipitation" not in text  # action text, not a code
    finally:
        db.close()


def test_health_module_still_imports_no_weather() -> None:
    source = _HEALTH_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_substr = (
        "weather",
        "open_meteo",
        "environment",
        "aqi",
        "WeatherService",
        "OpenMeteo",
        "alert_producer",
        "scenario",
    )
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                names = [node.module or ""] + [a.name for a in node.names]
            joined = " ".join(names).lower()
            for bad in forbidden_substr:
                assert bad.lower() not in joined, f"forbidden import touch: {names}"


def test_zone_not_used_in_health_severity() -> None:
    metrics = {
        "power_draw_kw": 180.0,
        "traction_load_pct": 55.0 * 1.30,
        "voltage_kv": 25.0,
        "substation_online": 1.0,
    }
    nominals = {
        "nominal_power_draw_kw": 180.0,
        "nominal_traction_load_pct": 55.0,
        "nominal_voltage_kv": 25.0,
    }
    results = [
        rail_health.evaluate_asset_condition(
            asset_id="TRAC-X-01",
            zone_id=zone,
            asset_type="traction_substation",
            metrics=metrics,
            nominals=nominals,
        )
        for zone in ("zone-a", "zone-b", "zone-c", "zone-d")
    ]
    assert len({r.condition for r in results}) == 1
    assert all(r.condition == "high_risk" for r in results)


def test_infer_source_rail_telemetry_not_xgboost() -> None:
    assert _infer_recommendation_source("rail_signal_offline") == "telemetry"
    assert _infer_recommendation_source("rail_traction_load_critical") == "telemetry"
    assert _infer_recommendation_source("rail_xgboost_maintenance_risk") == "maintenance"
