"""U4.4 — Rail rule-based health / condition assessment."""

from __future__ import annotations

import ast
from pathlib import Path

from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Asset, WorkOrder
from app.services.rail_service import RailService
from app.simulator.rail.asset_simulator import RailAssetSimulator
from app.simulator.rail.scenarios import RailScenarioMode
from app.utilities.rail import health as rail_health

_HEALTH_PATH = (
    Path(__file__).resolve().parents[1] / "app" / "utilities" / "rail" / "health.py"
)

_CONDITION_RANK = {
    "healthy": 0,
    "warning": 1,
    "high_risk": 2,
    "critical": 3,
    "unavailable": 4,
}


def _sig_nominals() -> dict[str, float]:
    return {"nominal_power_draw_kw": 12.0}


def _trac_nominals() -> dict[str, float]:
    return {
        "nominal_power_draw_kw": 180.0,
        "nominal_traction_load_pct": 55.0,
        "nominal_voltage_kv": 25.0,
    }


def _sid_nominals() -> dict[str, float]:
    return {
        "nominal_power_draw_kw": 6.0,
        "nominal_siding_occupancy_pct": 40.0,
    }


def _healthy_sig() -> dict[str, float]:
    return {"power_draw_kw": 12.0, "signal_ok": 1.0, "interlocking_ok": 1.0}


def _healthy_trac() -> dict[str, float]:
    return {
        "power_draw_kw": 180.0,
        "traction_load_pct": 55.0,
        "voltage_kv": 25.0,
        "substation_online": 1.0,
    }


def _healthy_sid() -> dict[str, float]:
    return {"power_draw_kw": 6.0, "siding_occupancy_pct": 40.0}


def test_healthy_nominals_all_types() -> None:
    cases = [
        ("SIG-A-01", "signalling_cabin", _healthy_sig(), _sig_nominals()),
        ("TRAC-A-01", "traction_substation", _healthy_trac(), _trac_nominals()),
        ("SID-A-01", "freight_siding", _healthy_sid(), _sid_nominals()),
    ]
    for asset_id, asset_type, metrics, nominals in cases:
        result = rail_health.evaluate_asset_condition(
            asset_id=asset_id,
            zone_id="zone-a",
            asset_type=asset_type,
            metrics=metrics,
            nominals=nominals,
        )
        assert result.condition == "healthy", asset_id
        assert result.alert_codes == [], asset_id
        assert result.utility_kind == "rail"
        assert result.assessment_kind == "rule_based_condition_assessment"
        assert result.health_score >= 90.0
        assert "ml" not in result.assessment_kind.lower()


def test_signal_offline_unavailable_dominates() -> None:
    result = rail_health.evaluate_asset_condition(
        asset_id="SIG-A-01",
        zone_id="zone-a",
        asset_type="signalling_cabin",
        metrics={"power_draw_kw": 12.0, "signal_ok": 0.0, "interlocking_ok": 1.0},
        nominals=_sig_nominals(),
    )
    assert result.condition == "unavailable"
    assert "signal_offline" in result.alert_codes


def test_interlocking_offline_unavailable() -> None:
    result = rail_health.evaluate_asset_condition(
        asset_id="SIG-A-01",
        zone_id="zone-a",
        asset_type="signalling_cabin",
        metrics={"power_draw_kw": 12.0, "signal_ok": 1.0, "interlocking_ok": 0.0},
        nominals=_sig_nominals(),
    )
    assert result.condition == "unavailable"
    assert "interlocking_offline" in result.alert_codes


def test_substation_offline_dominates_severe_traction() -> None:
    result = rail_health.evaluate_asset_condition(
        asset_id="TRAC-A-01",
        zone_id="zone-a",
        asset_type="traction_substation",
        metrics={
            "power_draw_kw": 180.0,
            "traction_load_pct": 55.0 * 1.50,  # severe overshoot
            "voltage_kv": 25.0,
            "substation_online": 0.0,
        },
        nominals=_trac_nominals(),
    )
    assert result.condition == "unavailable"
    assert "substation_offline" in result.alert_codes


def test_power_relative_bands() -> None:
    warn = rail_health.evaluate_asset_condition(
        asset_id="SIG-A-01",
        zone_id="zone-a",
        asset_type="signalling_cabin",
        metrics={
            "power_draw_kw": 12.0 * 1.15,  # 15% deviation
            "signal_ok": 1.0,
            "interlocking_ok": 1.0,
        },
        nominals=_sig_nominals(),
    )
    assert warn.condition == "warning"
    assert "power_draw_elevated" in warn.alert_codes

    high = rail_health.evaluate_asset_condition(
        asset_id="SIG-A-01",
        zone_id="zone-a",
        asset_type="signalling_cabin",
        metrics={
            "power_draw_kw": 12.0 * 1.30,  # 30% deviation
            "signal_ok": 1.0,
            "interlocking_ok": 1.0,
        },
        nominals=_sig_nominals(),
    )
    assert high.condition == "high_risk"
    assert "power_draw_high" in high.alert_codes

    crit = rail_health.evaluate_asset_condition(
        asset_id="SIG-A-01",
        zone_id="zone-a",
        asset_type="signalling_cabin",
        metrics={
            "power_draw_kw": 12.0 * 1.50,  # 50% deviation
            "signal_ok": 1.0,
            "interlocking_ok": 1.0,
        },
        nominals=_sig_nominals(),
    )
    assert crit.condition == "critical"
    assert "power_draw_critical" in crit.alert_codes


def test_traction_overshoot_bands() -> None:
    warn = rail_health.evaluate_asset_condition(
        asset_id="TRAC-A-01",
        zone_id="zone-a",
        asset_type="traction_substation",
        metrics={
            "power_draw_kw": 180.0,
            "traction_load_pct": 55.0 * 1.15,  # 15% overshoot
            "voltage_kv": 25.0,
            "substation_online": 1.0,
        },
        nominals=_trac_nominals(),
    )
    assert warn.condition == "warning"
    assert "traction_load_elevated" in warn.alert_codes

    high = rail_health.evaluate_asset_condition(
        asset_id="TRAC-A-01",
        zone_id="zone-a",
        asset_type="traction_substation",
        metrics={
            "power_draw_kw": 180.0,
            "traction_load_pct": 55.0 * 1.30,  # 30% overshoot
            "voltage_kv": 25.0,
            "substation_online": 1.0,
        },
        nominals=_trac_nominals(),
    )
    assert high.condition == "high_risk"
    assert "traction_load_high" in high.alert_codes

    crit = rail_health.evaluate_asset_condition(
        asset_id="TRAC-A-01",
        zone_id="zone-a",
        asset_type="traction_substation",
        metrics={
            "power_draw_kw": 180.0,
            "traction_load_pct": 55.0 * 1.50,  # 50% overshoot
            "voltage_kv": 25.0,
            "substation_online": 1.0,
        },
        nominals=_trac_nominals(),
    )
    assert crit.condition == "critical"
    assert "traction_load_critical" in crit.alert_codes


def test_voltage_deviation_bands() -> None:
    # Collapse: 25 * 0.90 = 10% relative deviation → warn (VOLTAGE_REL_WARN=0.08)
    warn = rail_health.evaluate_asset_condition(
        asset_id="TRAC-A-01",
        zone_id="zone-a",
        asset_type="traction_substation",
        metrics={
            "power_draw_kw": 180.0,
            "traction_load_pct": 55.0,
            "voltage_kv": 25.0 * 0.90,
            "substation_online": 1.0,
        },
        nominals=_trac_nominals(),
    )
    assert warn.condition == "warning"
    assert "voltage_elevated" in warn.alert_codes

    # Swell: 25 * 1.20 = 20% → high (VOLTAGE_REL_HIGH=0.15)
    high = rail_health.evaluate_asset_condition(
        asset_id="TRAC-A-01",
        zone_id="zone-a",
        asset_type="traction_substation",
        metrics={
            "power_draw_kw": 180.0,
            "traction_load_pct": 55.0,
            "voltage_kv": 25.0 * 1.20,
            "substation_online": 1.0,
        },
        nominals=_trac_nominals(),
    )
    assert high.condition == "high_risk"
    assert "voltage_high" in high.alert_codes

    crit = rail_health.evaluate_asset_condition(
        asset_id="TRAC-A-01",
        zone_id="zone-a",
        asset_type="traction_substation",
        metrics={
            "power_draw_kw": 180.0,
            "traction_load_pct": 55.0,
            "voltage_kv": 25.0 * 0.65,  # 35% collapse
            "substation_online": 1.0,
        },
        nominals=_trac_nominals(),
    )
    assert crit.condition == "critical"
    assert "voltage_critical" in crit.alert_codes


def test_siding_occupancy_overshoot_bands() -> None:
    warn = rail_health.evaluate_asset_condition(
        asset_id="SID-A-01",
        zone_id="zone-a",
        asset_type="freight_siding",
        metrics={
            "power_draw_kw": 6.0,
            "siding_occupancy_pct": 40.0 * 1.20,  # 20% overshoot
        },
        nominals=_sid_nominals(),
    )
    assert warn.condition == "warning"
    assert "siding_occupancy_elevated" in warn.alert_codes

    high = rail_health.evaluate_asset_condition(
        asset_id="SID-A-01",
        zone_id="zone-a",
        asset_type="freight_siding",
        metrics={
            "power_draw_kw": 6.0,
            "siding_occupancy_pct": 40.0 * 1.40,  # 40% overshoot
        },
        nominals=_sid_nominals(),
    )
    assert high.condition == "high_risk"
    assert "siding_occupancy_high" in high.alert_codes

    crit = rail_health.evaluate_asset_condition(
        asset_id="SID-A-01",
        zone_id="zone-a",
        asset_type="freight_siding",
        metrics={
            "power_draw_kw": 6.0,
            "siding_occupancy_pct": 40.0 * 1.60,  # 60% overshoot
        },
        nominals=_sid_nominals(),
    )
    assert crit.condition == "critical"
    assert "siding_occupancy_critical" in crit.alert_codes


def test_discrete_beats_continuous_precedence() -> None:
    result = rail_health.evaluate_asset_condition(
        asset_id="TRAC-D-01",
        zone_id="zone-d",
        asset_type="traction_substation",
        metrics={
            "power_draw_kw": 180.0 * 1.50,
            "traction_load_pct": 55.0 * 1.50,
            "voltage_kv": 25.0 * 0.60,
            "substation_online": 0.0,
        },
        nominals=_trac_nominals(),
    )
    assert result.condition == "unavailable"
    assert "substation_offline" in result.alert_codes


def test_no_telemetry_unavailable() -> None:
    result = rail_health.evaluate_asset_condition(
        asset_id="SIG-A-01",
        zone_id="zone-a",
        asset_type="signalling_cabin",
        metrics={},
        nominals=_sig_nominals(),
    )
    assert result.condition == "unavailable"


def test_missing_nominal_skips_band_honestly() -> None:
    """Missing nominal → that continuous band is skipped (peer behavior)."""
    result = rail_health.evaluate_asset_condition(
        asset_id="TRAC-A-01",
        zone_id="zone-a",
        asset_type="traction_substation",
        metrics={
            "power_draw_kw": 180.0 * 2.0,  # would be critical if nominal present
            "traction_load_pct": 55.0,
            "voltage_kv": 25.0,
            "substation_online": 1.0,
        },
        nominals={
            # omit nominal_power_draw_kw
            "nominal_traction_load_pct": 55.0,
            "nominal_voltage_kv": 25.0,
        },
    )
    assert result.condition == "healthy"
    assert "power_draw_critical" not in result.alert_codes
    assert "power_draw_elevated" not in result.alert_codes


def test_zone_id_not_used_as_decision_input() -> None:
    metrics = {
        "power_draw_kw": 180.0,
        "traction_load_pct": 55.0 * 1.30,
        "voltage_kv": 25.0,
        "substation_online": 1.0,
    }
    nominals = _trac_nominals()
    a = rail_health.evaluate_asset_condition(
        asset_id="TRAC-A-01",
        zone_id="zone-a",
        asset_type="traction_substation",
        metrics=metrics,
        nominals=nominals,
    )
    d = rail_health.evaluate_asset_condition(
        asset_id="TRAC-D-01",
        zone_id="zone-d",
        asset_type="traction_substation",
        metrics=metrics,
        nominals=nominals,
    )
    assert a.condition == d.condition == "high_risk"
    assert a.alert_codes == d.alert_codes


def test_health_module_imports_no_weather_or_env() -> None:
    """Architecture lock: health.py must not import weather/env stacks."""
    source = _HEALTH_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_substr = (
        "weather",
        "open_meteo",
        "environment",
        "aqi",
        "WeatherService",
        "OpenMeteo",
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


def test_sim_tick_updates_asset_health_condition() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RailAssetSimulator(
            db, seed=42, mode=RailScenarioMode.NORMAL, weather_enabled=False
        )
        for _ in range(3):
            sim.persist_tick()

        assets = db.query(Asset).filter(Asset.utility_kind == "rail").all()
        assert len(assets) == 12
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
    finally:
        db.close()


def test_persist_evaluate_true_updates_health_no_wo() -> None:
    seed_all()
    db = SessionLocal()
    try:
        from datetime import datetime, timezone

        from app.api.schemas.telemetry import TelemetryEnvelope
        from app.domain.models import Telemetry
        from app.services.telemetry_service import TelemetryService

        wo_before = db.query(WorkOrder).count()

        db.query(Telemetry).filter(
            Telemetry.sensor_id == "SNS-SIG-A-01-signal_ok"
        ).delete(synchronize_session=False)
        db.commit()

        svc = TelemetryService(db)
        svc.persist_envelope(
            asset_id="SIG-A-01",
            metric_key="signal_ok",
            envelope=TelemetryEnvelope(
                value=0.0,
                unit="0-1",
                quality="good",
                metric_key="signal_ok",
                recorded_at=datetime.now(timezone.utc),
            ),
            utility_kind="rail",
            commit=True,
            evaluate_rail=True,
        )

        asset = db.get(Asset, "SIG-A-01")
        assert asset is not None
        assert dict(asset.profile or {}).get("condition") == "unavailable"
        assert "signal_offline" in (
            dict(asset.profile or {}).get("condition_alert_codes") or []
        )
        assert db.query(WorkOrder).count() == wo_before
        assert RailService is not None
    finally:
        db.close()


def test_mixed_sim_zone_cd_worse_than_ab_on_average() -> None:
    """Soft assert: after enough mixed ticks, C/D trend harsher than A/B."""
    seed_all()
    db = SessionLocal()
    try:
        sim = RailAssetSimulator(
            db, seed=42, mode=RailScenarioMode.MIXED, weather_enabled=False
        )
        for _ in range(18):
            sim.persist_tick()

        assets = db.query(Asset).filter(Asset.utility_kind == "rail").all()

        def zone_mean_rank(zone_id: str) -> float:
            ranks = [
                _CONDITION_RANK.get(
                    str(dict(a.profile or {}).get("condition") or "healthy"), 0
                )
                for a in assets
                if a.zone_id == zone_id
            ]
            assert ranks
            return sum(ranks) / len(ranks)

        rank_ab = (zone_mean_rank("zone-a") + zone_mean_rank("zone-b")) / 2.0
        rank_cd = (zone_mean_rank("zone-c") + zone_mean_rank("zone-d")) / 2.0
        assert rank_cd > rank_ab

        mean_health = {
            z: sum(float(a.health) for a in assets if a.zone_id == z)
            / max(1, sum(1 for a in assets if a.zone_id == z))
            for z in ("zone-a", "zone-b", "zone-c", "zone-d")
        }
        assert (mean_health["zone-c"] + mean_health["zone-d"]) / 2.0 < (
            mean_health["zone-a"] + mean_health["zone-b"]
        ) / 2.0
    finally:
        db.close()
