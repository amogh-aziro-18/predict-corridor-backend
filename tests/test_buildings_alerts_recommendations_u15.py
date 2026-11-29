"""U1.5 — Buildings alerts (set-diff) + operational recommendations."""

from __future__ import annotations

from app.api.schemas.telemetry import TelemetryEnvelope
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.enums import AlertStatus
from app.domain.models import Alert, Asset, WorkOrder
from app.domain.repositories import AlertRepository
from app.services.buildings_service import BuildingsService
from app.services.operational_intelligence_service import OperationalIntelligenceService
from app.services.recommendation_service import (
    RecommendationService,
    _infer_recommendation_source,
)
from app.services.telemetry_service import TelemetryService
from app.utilities.buildings import health as buildings_health
from app.utilities.buildings.alert_producer import (
    known_buildings_alert_codes,
    sync_buildings_asset_alerts,
)

_UNITS = {
    "space_temp_c": "°C",
    "hvac_load_pct": "%",
    "power_draw_kw": "kW",
    "fire_panel_ok": "0-1",
    "service_up": "0-1",
}


def _seed() -> None:
    seed_all()


def _clear_buildings_alerts(db, asset_id: str | None = None) -> None:
    q = db.query(Alert).filter(Alert.utility_kind == "buildings")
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
    if asset.type == "admin_block":
        defaults = {"nominal_space_temp_c": 24.0, "nominal_power_draw_kw": 45.0}
    elif asset.type == "hvac_plant":
        defaults = {
            "nominal_space_temp_c": 22.0,
            "nominal_hvac_load_pct": 55.0,
            "nominal_power_draw_kw": 120.0,
        }
    elif asset.type == "fire_system":
        defaults = {"nominal_power_draw_kw": 2.5}
    elif asset.type == "utility_block":
        defaults = {"nominal_power_draw_kw": 35.0}
    if nominals:
        defaults.update(nominals)
    profile.update(defaults)
    profile.update(metrics)
    asset.profile = profile
    db.flush()

    # Clear prior series for these sensors so injected values dominate.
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
                utility_kind="buildings",
                commit=False,
                evaluate_buildings=False,
            )
    BuildingsService(db).evaluate_condition(asset_id)
    db.commit()
    db.refresh(asset)
    return asset


def _oi_for_asset(db, asset_id: str) -> list:
    return [
        d
        for d in OperationalIntelligenceService(db).generate(
            scenario_key="normal", scenario_intensity=0.0
        )
        if d.affected_asset == asset_id and d.rule_code.startswith("buildings_")
    ]


def test_fault_codes_create_open_alerts() -> None:
    _seed()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "FIRE-A-01").one()
        _clear_buildings_alerts(db, asset.id)
        sync_buildings_asset_alerts(
            db, asset=asset, codes=["fire_panel_fault", "power_draw_elevated"]
        )
        db.commit()
        open_alerts = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.utility_kind == "buildings",
                Alert.status == AlertStatus.OPEN.value,
            )
            .all()
        )
        assert {a.alert_code for a in open_alerts} == {
            "fire_panel_fault",
            "power_draw_elevated",
        }
        assert all(a.source == "telemetry" for a in open_alerts)
        by_code = {a.alert_code: a.severity for a in open_alerts}
        assert by_code["fire_panel_fault"] == "critical"
        assert by_code["power_draw_elevated"] == "medium"
    finally:
        db.close()


def test_cleared_code_resolves_previous_alert() -> None:
    _seed()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "ADM-A-01").one()
        _clear_buildings_alerts(db, asset.id)
        sync_buildings_asset_alerts(db, asset=asset, codes=["service_down"])
        db.commit()
        assert (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.alert_code == "service_down",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
            == 1
        )
        sync_buildings_asset_alerts(db, asset=asset, codes=[])
        db.commit()
        resolved = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.alert_code == "service_down",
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
        asset = db.query(Asset).filter(Asset.id == "HVAC-C-01").one()
        _clear_buildings_alerts(db, asset.id)
        codes = ["space_temp_high", "hvac_load_elevated"]
        sync_buildings_asset_alerts(db, asset=asset, codes=codes)
        db.commit()
        first = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.utility_kind == "buildings",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
        )
        sync_buildings_asset_alerts(db, asset=asset, codes=codes)
        db.commit()
        second = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.utility_kind == "buildings",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
        )
        assert first == len(codes)
        assert second == first
    finally:
        db.close()


def test_healthy_asset_no_spurious_critical_alerts() -> None:
    _seed()
    db = SessionLocal()
    try:
        _clear_buildings_alerts(db, "FIRE-A-01")
        asset = _set_profile_and_evaluate(
            db,
            asset_id="FIRE-A-01",
            metrics={"fire_panel_ok": 1.0, "power_draw_kw": 2.5},
        )
        assert asset.profile.get("condition") == "healthy"
        open_critical = (
            db.query(Alert)
            .filter(
                Alert.asset_id == "FIRE-A-01",
                Alert.utility_kind == "buildings",
                Alert.status == AlertStatus.OPEN.value,
                Alert.alert_code.in_(("fire_panel_fault", "service_down")),
            )
            .count()
        )
        assert open_critical == 0
    finally:
        db.close()


def test_evaluate_condition_opens_fire_panel_alert() -> None:
    _seed()
    db = SessionLocal()
    try:
        _clear_buildings_alerts(db, "FIRE-B-01")
        asset = _set_profile_and_evaluate(
            db,
            asset_id="FIRE-B-01",
            metrics={"fire_panel_ok": 0.0, "power_draw_kw": 2.5},
        )
        assert asset.profile.get("condition") == "critical"
        row = (
            db.query(Alert)
            .filter(
                Alert.asset_id == "FIRE-B-01",
                Alert.alert_code == "fire_panel_fault",
                Alert.status == AlertStatus.OPEN.value,
            )
            .one()
        )
        assert row.severity == "critical"
    finally:
        db.close()


def test_oi_buildings_drafts_under_stress() -> None:
    _seed()
    db = SessionLocal()
    try:
        before_wo = db.query(WorkOrder).count()
        _set_profile_and_evaluate(
            db,
            asset_id="HVAC-C-01",
            metrics={
                "space_temp_c": 40.0,
                "hvac_load_pct": 55.0,
                "power_draw_kw": 120.0,
            },
        )
        drafts = _oi_for_asset(db, "HVAC-C-01")
        assert any(d.rule_code == "buildings_space_temp_critical" for d in drafts)
        chosen = next(d for d in drafts if d.rule_code.startswith("buildings_"))
        assert _infer_recommendation_source(chosen.rule_code) == "telemetry"
        assert "human-initiated" in chosen.recommendation.lower() or "operator review" in (
            chosen.recommendation.lower()
        )

        recs = RecommendationService(db).list_recommendations()
        buildings_recs = [
            r for r in recs if (r.rule_code or "").startswith("buildings_")
        ]
        assert any(r.affected_asset == "HVAC-C-01" for r in buildings_recs)
        assert db.query(WorkOrder).count() == before_wo
    finally:
        db.close()


def test_oi_fire_panel_and_service_down_rules() -> None:
    _seed()
    db = SessionLocal()
    try:
        _set_profile_and_evaluate(
            db,
            asset_id="FIRE-C-01",
            metrics={"fire_panel_ok": 0.0, "power_draw_kw": 3.5},
        )
        fire_drafts = _oi_for_asset(db, "FIRE-C-01")
        assert any(d.rule_code == "buildings_fire_panel_fault" for d in fire_drafts)

        _set_profile_and_evaluate(
            db,
            asset_id="UTIL-D-01",
            metrics={"service_up": 0.0, "power_draw_kw": 48.0},
        )
        util_drafts = _oi_for_asset(db, "UTIL-D-01")
        assert any(d.rule_code == "buildings_service_down" for d in util_drafts)
    finally:
        db.close()


def test_unavailable_not_an_alert_code() -> None:
    assert "unavailable" not in known_buildings_alert_codes()
    assert "fire_panel_fault" in known_buildings_alert_codes()
    assert "service_down" in known_buildings_alert_codes()


def test_zone_not_used_in_health_severity() -> None:
    metrics = {"space_temp_c": 36.0, "hvac_load_pct": 55.0, "power_draw_kw": 120.0}
    nominals = {
        "nominal_space_temp_c": 22.0,
        "nominal_hvac_load_pct": 55.0,
        "nominal_power_draw_kw": 120.0,
    }
    results = [
        buildings_health.evaluate_asset_condition(
            asset_id="HVAC-X-01",
            zone_id=zone,
            asset_type="hvac_plant",
            metrics=metrics,
            nominals=nominals,
        )
        for zone in ("zone-a", "zone-b", "zone-c", "zone-d")
    ]
    assert len({r.condition for r in results}) == 1
    assert all(r.condition == "high_risk" for r in results)
