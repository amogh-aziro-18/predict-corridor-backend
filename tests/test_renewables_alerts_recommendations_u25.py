"""U2.5 — Renewables alerts (set-diff) + OI telemetry + weather/env copy."""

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
from app.services.recommendation_service import (
    RecommendationService,
    _infer_recommendation_source,
)
from app.services.renewables_service import RenewablesService
from app.services.telemetry_service import TelemetryService
from app.services.weather_impact_service import _STATIC_METADATA_NOTE
from app.utilities.renewables import health as renewables_health
from app.utilities.renewables.alert_producer import (
    known_renewables_alert_codes,
    sync_renewables_asset_alerts,
)

_HEALTH_PATH = (
    Path(__file__).resolve().parents[1] / "app" / "utilities" / "renewables" / "health.py"
)

_UNITS = {
    "active_power_kw": "kW",
    "energy_today_kwh": "kWh",
    "solar_irradiance_wm2": "W/m²",
    "wind_speed_ms": "m/s",
    "inverter_efficiency_pct": "%",
    "inverter_online": "0-1",
}


def _seed() -> None:
    seed_all()


def _clear_renewables_alerts(db, asset_id: str | None = None) -> None:
    q = db.query(Alert).filter(Alert.utility_kind == "renewables")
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
    if asset.type == "solar_array":
        defaults = {
            "nominal_active_power_kw": 250.0,
            "nominal_energy_today_kwh": 1200.0,
            "nominal_solar_irradiance_wm2": 800.0,
        }
    elif asset.type == "wind_turbine":
        defaults = {
            "nominal_active_power_kw": 500.0,
            "nominal_energy_today_kwh": 2400.0,
            "nominal_wind_speed_ms": 8.0,
        }
    elif asset.type == "inverter_station":
        defaults = {
            "nominal_active_power_kw": 750.0,
            "nominal_inverter_efficiency_pct": 96.0,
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
                utility_kind="renewables",
                commit=False,
                evaluate_renewables=False,
            )
    RenewablesService(db).evaluate_condition(asset_id)
    db.commit()
    db.refresh(asset)
    return asset


def _oi_for_asset(db, asset_id: str) -> list:
    return [
        d
        for d in OperationalIntelligenceService(db).generate(
            scenario_key="normal", scenario_intensity=0.0
        )
        if d.affected_asset == asset_id and d.rule_code.startswith("renewables_")
    ]


def test_fault_codes_create_open_alerts() -> None:
    _seed()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "INV-A-01").one()
        _clear_renewables_alerts(db, asset.id)
        sync_renewables_asset_alerts(
            db, asset=asset, codes=["inverter_offline", "active_power_elevated"]
        )
        db.commit()
        open_alerts = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.utility_kind == "renewables",
                Alert.status == AlertStatus.OPEN.value,
            )
            .all()
        )
        assert {a.alert_code for a in open_alerts} == {
            "inverter_offline",
            "active_power_elevated",
        }
        assert all(a.source == "telemetry" for a in open_alerts)
        by_code = {a.alert_code: a.severity for a in open_alerts}
        assert by_code["inverter_offline"] == "critical"
        assert by_code["active_power_elevated"] == "medium"
    finally:
        db.close()


def test_cleared_code_resolves_previous_alert() -> None:
    _seed()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "INV-B-01").one()
        _clear_renewables_alerts(db, asset.id)
        sync_renewables_asset_alerts(db, asset=asset, codes=["inverter_offline"])
        db.commit()
        assert (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.alert_code == "inverter_offline",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
            == 1
        )
        sync_renewables_asset_alerts(db, asset=asset, codes=[])
        db.commit()
        resolved = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.alert_code == "inverter_offline",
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
        asset = db.query(Asset).filter(Asset.id == "SOL-C-01").one()
        _clear_renewables_alerts(db, asset.id)
        codes = ["active_power_high", "solar_irradiance_low"]
        sync_renewables_asset_alerts(db, asset=asset, codes=codes)
        db.commit()
        first = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.utility_kind == "renewables",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
        )
        sync_renewables_asset_alerts(db, asset=asset, codes=codes)
        db.commit()
        second = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.utility_kind == "renewables",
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
        _clear_renewables_alerts(db, "INV-A-01")
        asset = _set_profile_and_evaluate(
            db,
            asset_id="INV-A-01",
            metrics={
                "active_power_kw": 0.0,
                "inverter_efficiency_pct": 96.0,
                "inverter_online": 0.0,
            },
        )
        assert asset.profile.get("condition") == "unavailable"
        row = (
            db.query(Alert)
            .filter(
                Alert.asset_id == "INV-A-01",
                Alert.alert_code == "inverter_offline",
                Alert.status == AlertStatus.OPEN.value,
            )
            .one()
        )
        assert row.severity == "critical"
        assert db.query(WorkOrder).count() == before_wo
    finally:
        db.close()


def test_evaluate_critical_shortfall_opens_and_clears() -> None:
    _seed()
    db = SessionLocal()
    try:
        before_wo = db.query(WorkOrder).count()
        _clear_renewables_alerts(db, "SOL-A-01")
        asset = _set_profile_and_evaluate(
            db,
            asset_id="SOL-A-01",
            metrics={
                "active_power_kw": 100.0,  # severe shortfall vs 250
                "energy_today_kwh": 1200.0,
                "solar_irradiance_wm2": 800.0,
            },
        )
        assert asset.profile.get("condition") == "critical"
        assert (
            db.query(Alert)
            .filter(
                Alert.asset_id == "SOL-A-01",
                Alert.alert_code == "active_power_critical",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
            == 1
        )

        _set_profile_and_evaluate(
            db,
            asset_id="SOL-A-01",
            metrics={
                "active_power_kw": 250.0,
                "energy_today_kwh": 1200.0,
                "solar_irradiance_wm2": 800.0,
            },
        )
        assert (
            db.query(Alert)
            .filter(
                Alert.asset_id == "SOL-A-01",
                Alert.alert_code == "active_power_critical",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
            == 0
        )
        assert (
            db.query(Alert)
            .filter(
                Alert.asset_id == "SOL-A-01",
                Alert.alert_code == "active_power_critical",
                Alert.status == AlertStatus.RESOLVED.value,
            )
            .count()
            >= 1
        )
        assert db.query(WorkOrder).count() == before_wo
    finally:
        db.close()


def test_oi_renewables_drafts_under_stress() -> None:
    _seed()
    db = SessionLocal()
    try:
        before_wo = db.query(WorkOrder).count()
        _set_profile_and_evaluate(
            db,
            asset_id="SOL-C-01",
            metrics={
                "active_power_kw": 100.0,
                "energy_today_kwh": 1050.0,
                "solar_irradiance_wm2": 720.0,
            },
        )
        # Use generate() only — avoids live weather/env HTTP in RecommendationService.
        drafts = _oi_for_asset(db, "SOL-C-01")
        assert any(d.rule_code == "renewables_active_power_critical" for d in drafts)
        chosen = next(d for d in drafts if d.rule_code.startswith("renewables_"))
        assert _infer_recommendation_source(chosen.rule_code) == "telemetry"
        assert "human-initiated" in chosen.recommendation.lower() or "operator review" in (
            chosen.recommendation.lower()
        )
        assert RecommendationService is not None  # aggregate path still importable
        assert db.query(WorkOrder).count() == before_wo
    finally:
        db.close()


def test_oi_inverter_offline_rule() -> None:
    _seed()
    db = SessionLocal()
    try:
        _set_profile_and_evaluate(
            db,
            asset_id="INV-C-01",
            metrics={
                "active_power_kw": 0.0,
                "inverter_efficiency_pct": 94.5,
                "inverter_online": 0.0,
            },
        )
        drafts = _oi_for_asset(db, "INV-C-01")
        assert any(d.rule_code == "renewables_inverter_offline" for d in drafts)
    finally:
        db.close()


def test_unavailable_not_an_alert_code() -> None:
    assert "unavailable" not in known_renewables_alert_codes()
    assert "inverter_offline" in known_renewables_alert_codes()
    assert "active_power_critical" in known_renewables_alert_codes()


def test_weather_env_copy_mentions_renewables_generation_risk() -> None:
    """Existing weather/env rule_codes; copy mentions renewables when enabled."""
    _seed()
    db = SessionLocal()
    try:
        oi = OperationalIntelligenceService(db)
        assert oi._renewables_in_scope() is True

        fake_signal = SimpleNamespace(
            signal_type=SimpleNamespace(value="wind_speed"),
            severity="high",
        )
        weather_text = oi._weather_recommendation_action(
            fake_signal, "Current", "corridor-wide"
        )
        assert "renewables generation risk" in weather_text.lower()
        assert "does not confirm plant failure" in weather_text.lower()

        env_text = oi._environment_recommendation_action(
            signal_type="aqi",
            severity="high",
            timing="Current",
            scope_label="corridor-wide",
            is_aqi=True,
        )
        assert "renewables generation risk" in env_text.lower()
        assert "us_aqi" in env_text.lower()

        # Metadata note includes Renewables when documenting enabled utilities.
        assert "Renewables" in _STATIC_METADATA_NOTE

        # No new weather rule_code family invented.
        note = oi._renewables_generation_risk_note()
        assert "renewables generation-risk" in note.lower()
        assert "mutate rule-based" in note.lower()
    finally:
        db.close()


def test_weather_copy_keeps_existing_rule_code_identity() -> None:
    """Draft builder still uses weather_* / environment_* codes — not renewables-weather_*."""
    _seed()
    db = SessionLocal()
    try:
        oi = OperationalIntelligenceService(db)
        # Unit-level: action helpers do not mint rule codes.
        text = oi._weather_recommendation_action(
            SimpleNamespace(
                signal_type=SimpleNamespace(value="precipitation"),
                severity="medium",
            ),
            "Forecast",
            "zone zone-a",
        )
        assert "renewables_weather" not in text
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
        "active_power_kw": 250.0 * 0.75,
        "energy_today_kwh": 1200.0,
        "solar_irradiance_wm2": 800.0,
    }
    nominals = {"nominal_active_power_kw": 250.0}
    results = [
        renewables_health.evaluate_asset_condition(
            asset_id="SOL-X-01",
            zone_id=zone,
            asset_type="solar_array",
            metrics=metrics,
            nominals=nominals,
        )
        for zone in ("zone-a", "zone-b", "zone-c", "zone-d")
    ]
    assert len({r.condition for r in results}) == 1
    assert all(r.condition == "high_risk" for r in results)
