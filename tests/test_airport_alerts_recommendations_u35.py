"""U3.5 — Airport alerts (set-diff) + OI telemetry + weather/env airport ops copy."""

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
from app.services.airport_service import AirportService
from app.services.operational_intelligence_service import OperationalIntelligenceService
from app.services.recommendation_service import (
    RecommendationService,
    _infer_recommendation_source,
)
from app.services.telemetry_service import TelemetryService
from app.services.weather_impact_service import _STATIC_METADATA_NOTE
from app.utilities.airport import health as airport_health
from app.utilities.airport.alert_producer import (
    known_airport_alert_codes,
    sync_airport_asset_alerts,
)

_HEALTH_PATH = (
    Path(__file__).resolve().parents[1] / "app" / "utilities" / "airport" / "health.py"
)

_UNITS = {
    "power_draw_kw": "kW",
    "lighting_ok": "0-1",
    "fuel_level_pct": "%",
    "fuel_system_ok": "0-1",
    "space_temp_c": "°C",
    "hvac_load_pct": "%",
    "drainage_level_pct": "%",
    "pump_online": "0-1",
}


def _seed() -> None:
    seed_all()


def _clear_airport_alerts(db, asset_id: str | None = None) -> None:
    q = db.query(Alert).filter(Alert.utility_kind == "airport")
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
    if asset.type == "airfield_lighting":
        defaults = {"nominal_power_draw_kw": 25.0}
    elif asset.type == "fuel_farm":
        defaults = {
            "nominal_power_draw_kw": 20.0,
            "nominal_fuel_level_pct": 70.0,
        }
    elif asset.type == "terminal_hvac":
        defaults = {
            "nominal_power_draw_kw": 120.0,
            "nominal_space_temp_c": 24.0,
            "nominal_hvac_load_pct": 55.0,
        }
    elif asset.type == "apron_drainage":
        defaults = {
            "nominal_power_draw_kw": 8.0,
            "nominal_drainage_level_pct": 35.0,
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
                utility_kind="airport",
                commit=False,
                evaluate_airport=False,
            )
    AirportService(db).evaluate_condition(asset_id)
    db.commit()
    db.refresh(asset)
    return asset


def _oi_for_asset(db, asset_id: str) -> list:
    return [
        d
        for d in OperationalIntelligenceService(db).generate(
            scenario_key="normal", scenario_intensity=0.0
        )
        if d.affected_asset == asset_id and d.rule_code.startswith("airport_")
    ]


def test_fault_codes_create_open_alerts() -> None:
    _seed()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "RWY-A-01").one()
        _clear_airport_alerts(db, asset.id)
        sync_airport_asset_alerts(
            db, asset=asset, codes=["lighting_offline", "power_draw_elevated"]
        )
        db.commit()
        open_alerts = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.utility_kind == "airport",
                Alert.status == AlertStatus.OPEN.value,
            )
            .all()
        )
        assert {a.alert_code for a in open_alerts} == {
            "lighting_offline",
            "power_draw_elevated",
        }
        assert all(a.source == "telemetry" for a in open_alerts)
        by_code = {a.alert_code: a.severity for a in open_alerts}
        assert by_code["lighting_offline"] == "critical"
        assert by_code["power_draw_elevated"] == "medium"
    finally:
        db.close()


def test_cleared_code_resolves_previous_alert() -> None:
    _seed()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "FUEL-B-01").one()
        _clear_airport_alerts(db, asset.id)
        sync_airport_asset_alerts(db, asset=asset, codes=["fuel_system_offline"])
        db.commit()
        assert (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.alert_code == "fuel_system_offline",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
            == 1
        )
        sync_airport_asset_alerts(db, asset=asset, codes=[])
        db.commit()
        resolved = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.alert_code == "fuel_system_offline",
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
        asset = db.query(Asset).filter(Asset.id == "APR-C-01").one()
        _clear_airport_alerts(db, asset.id)
        codes = ["drainage_level_high", "pump_offline"]
        sync_airport_asset_alerts(db, asset=asset, codes=codes)
        db.commit()
        first = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.utility_kind == "airport",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
        )
        sync_airport_asset_alerts(db, asset=asset, codes=codes)
        db.commit()
        second = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.utility_kind == "airport",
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
        _clear_airport_alerts(db, "RWY-A-01")
        asset = _set_profile_and_evaluate(
            db,
            asset_id="RWY-A-01",
            metrics={"power_draw_kw": 0.0, "lighting_ok": 0.0},
        )
        assert asset.profile.get("condition") == "unavailable"
        row = (
            db.query(Alert)
            .filter(
                Alert.asset_id == "RWY-A-01",
                Alert.alert_code == "lighting_offline",
                Alert.status == AlertStatus.OPEN.value,
            )
            .one()
        )
        assert row.severity == "critical"
        assert db.query(WorkOrder).count() == before_wo
    finally:
        db.close()


def test_evaluate_critical_fuel_opens_and_clears() -> None:
    _seed()
    db = SessionLocal()
    try:
        before_wo = db.query(WorkOrder).count()
        _clear_airport_alerts(db, "FUEL-A-01")
        asset = _set_profile_and_evaluate(
            db,
            asset_id="FUEL-A-01",
            metrics={
                "power_draw_kw": 20.0,
                "fuel_level_pct": 30.0,  # severe shortfall vs 70
                "fuel_system_ok": 1.0,
            },
        )
        assert asset.profile.get("condition") == "critical"
        assert (
            db.query(Alert)
            .filter(
                Alert.asset_id == "FUEL-A-01",
                Alert.alert_code == "fuel_level_critical",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
            == 1
        )

        _set_profile_and_evaluate(
            db,
            asset_id="FUEL-A-01",
            metrics={
                "power_draw_kw": 20.0,
                "fuel_level_pct": 70.0,
                "fuel_system_ok": 1.0,
            },
        )
        assert (
            db.query(Alert)
            .filter(
                Alert.asset_id == "FUEL-A-01",
                Alert.alert_code == "fuel_level_critical",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
            == 0
        )
        assert (
            db.query(Alert)
            .filter(
                Alert.asset_id == "FUEL-A-01",
                Alert.alert_code == "fuel_level_critical",
                Alert.status == AlertStatus.RESOLVED.value,
            )
            .count()
            >= 1
        )
        assert db.query(WorkOrder).count() == before_wo
    finally:
        db.close()


def test_oi_airport_drafts_under_stress() -> None:
    _seed()
    db = SessionLocal()
    try:
        before_wo = db.query(WorkOrder).count()
        _set_profile_and_evaluate(
            db,
            asset_id="FUEL-C-01",
            metrics={
                "power_draw_kw": 18.0,
                "fuel_level_pct": 30.0,
                "fuel_system_ok": 1.0,
            },
        )
        drafts = _oi_for_asset(db, "FUEL-C-01")
        assert any(d.rule_code == "airport_fuel_level_critical" for d in drafts)
        chosen = next(d for d in drafts if d.rule_code.startswith("airport_"))
        assert _infer_recommendation_source(chosen.rule_code) == "telemetry"
        assert "human-initiated" in chosen.recommendation.lower() or "operator review" in (
            chosen.recommendation.lower()
        )
        assert RecommendationService is not None
        assert db.query(WorkOrder).count() == before_wo
    finally:
        db.close()


def test_oi_lighting_offline_rule() -> None:
    _seed()
    db = SessionLocal()
    try:
        _set_profile_and_evaluate(
            db,
            asset_id="RWY-C-01",
            metrics={"power_draw_kw": 0.0, "lighting_ok": 0.0},
        )
        drafts = _oi_for_asset(db, "RWY-C-01")
        assert any(d.rule_code == "airport_lighting_offline" for d in drafts)
        assert all(not d.rule_code.startswith("airport_xgboost_") for d in drafts)
    finally:
        db.close()


def test_unavailable_not_an_alert_code() -> None:
    assert "unavailable" not in known_airport_alert_codes()
    assert "lighting_offline" in known_airport_alert_codes()
    assert "fuel_level_critical" in known_airport_alert_codes()
    assert "drainage_level_rising" in known_airport_alert_codes()


def test_weather_env_copy_mentions_airport_ops_risk() -> None:
    """Existing weather/env rule_codes; copy mentions airport when enabled."""
    _seed()
    db = SessionLocal()
    try:
        oi = OperationalIntelligenceService(db)
        assert oi._airport_in_scope() is True

        precip_text = oi._weather_recommendation_action(
            SimpleNamespace(
                signal_type=SimpleNamespace(value="precipitation"),
                severity="high",
            ),
            "Current",
            "corridor-wide",
        )
        assert "airport ops risk" in precip_text.lower() or "apron" in precip_text.lower()
        assert "does not confirm airside failure" in precip_text.lower()
        assert "mutate" in precip_text.lower() and "health" in precip_text.lower()

        wind_text = oi._weather_recommendation_action(
            SimpleNamespace(
                signal_type=SimpleNamespace(value="wind_speed"),
                severity="high",
            ),
            "Forecast",
            "zone zone-a",
        )
        assert "airfield" in wind_text.lower()
        assert "airport" in wind_text.lower()

        env_text = oi._environment_recommendation_action(
            signal_type="aqi",
            severity="high",
            timing="Current",
            scope_label="corridor-wide",
            is_aqi=True,
        )
        assert "airport ops risk" in env_text.lower()
        assert "us_aqi" in env_text.lower()

        assert "Airport" in _STATIC_METADATA_NOTE

        note = oi._airport_ops_risk_note(signal_type="precipitation")
        assert "apron" in note.lower() or "drainage" in note.lower()
        assert "mutate rule-based" in note.lower()
        assert "airport" in note.lower()
    finally:
        db.close()


def test_weather_copy_keeps_existing_rule_code_identity() -> None:
    """Draft builder still uses weather_* / environment_* — not airport-weather_*."""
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
        assert "airport_weather" not in text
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
        "power_draw_kw": 20.0,
        "fuel_level_pct": 70.0 * 0.75,
        "fuel_system_ok": 1.0,
    }
    nominals = {"nominal_power_draw_kw": 20.0, "nominal_fuel_level_pct": 70.0}
    results = [
        airport_health.evaluate_asset_condition(
            asset_id="FUEL-X-01",
            zone_id=zone,
            asset_type="fuel_farm",
            metrics=metrics,
            nominals=nominals,
        )
        for zone in ("zone-a", "zone-b", "zone-c", "zone-d")
    ]
    assert len({r.condition for r in results}) == 1
    assert all(r.condition == "high_risk" for r in results)


def test_infer_source_airport_telemetry_not_xgboost() -> None:
    assert _infer_recommendation_source("airport_lighting_offline") == "telemetry"
    assert _infer_recommendation_source("airport_fuel_level_critical") == "telemetry"
    assert _infer_recommendation_source("airport_xgboost_maintenance_risk") == "maintenance"
