"""U4.3 — Rail simulator temporal telemetry + sticky discrete FSMs."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.core.errors import WeatherUnavailableError
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Asset, Telemetry
from app.simulator.rail.asset_simulator import RailAssetSimulator, _bias_from_current
from app.simulator.rail.scenarios import (
    MIXED_ZONE_BEHAVIOR,
    RailScenarioMode,
    ZoneRailBehavior,
    resolve_zone_behavior,
)
from app.simulator.rail.telemetry_generator import (
    CATALOG_METRICS,
    FAULT_ENTER_INTENSITY,
    DiscretePathState,
    RailTelemetryGenerator,
    WeatherBias,
)
from app.utilities.rail.metrics import ASSET_TYPE_METRICS, RAIL_METRICS
from app.utilities.rail.seed_catalog import RAIL_ASSET_IDS

# (3+4+2) × 4 zones = 36
EXPECTED_POINTS_PER_TICK = 36


def test_mixed_zone_behavior_mapping() -> None:
    assert (
        resolve_zone_behavior(RailScenarioMode.MIXED, "zone-a")
        == ZoneRailBehavior.NORMAL
    )
    assert (
        resolve_zone_behavior(RailScenarioMode.MIXED, "zone-b")
        == ZoneRailBehavior.NORMAL
    )
    assert (
        resolve_zone_behavior(RailScenarioMode.MIXED, "zone-c")
        == ZoneRailBehavior.DEGRADING
    )
    assert (
        resolve_zone_behavior(RailScenarioMode.MIXED, "zone-d")
        == ZoneRailBehavior.STRONG_DEGRADING
    )
    assert set(MIXED_ZONE_BEHAVIOR.keys()) == {"zone-a", "zone-b", "zone-c", "zone-d"}


def test_all_twelve_seeded_rail_assets_simulate() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RailAssetSimulator(
            db, seed=42, mode=RailScenarioMode.NORMAL, weather_enabled=False
        )
        count = sim.persist_tick()
        assert count == EXPECTED_POINTS_PER_TICK

        assets = db.query(Asset).filter(Asset.utility_kind == "rail").all()
        assert {a.id for a in assets} == set(RAIL_ASSET_IDS)
        assert {a.zone_id for a in assets} == {
            "zone-a",
            "zone-b",
            "zone-c",
            "zone-d",
        }

        for asset in assets:
            expected = set(ASSET_TYPE_METRICS[asset.type])
            keys = {
                r.metric_key
                for r in db.query(Telemetry)
                .filter(Telemetry.sensor_id.like(f"SNS-{asset.id}-%"))
                .all()
            }
            assert expected <= keys
            assert keys <= set(RAIL_METRICS.keys())
            # U4.4: persist_tick evaluates condition once per asset after metrics.
            profile = dict(asset.profile or {})
            assert profile.get("assessment_kind") == "rule_based_condition_assessment"
            assert 0.0 <= float(asset.health) <= 100.0
    finally:
        db.close()


def test_only_rail_metric_keys_generated() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RailAssetSimulator(
            db, seed=7, mode=RailScenarioMode.MIXED, weather_enabled=False
        )
        messages = sim.run_once_json()
        keys = {m["payload"]["metric_key"] for m in messages}
        assert keys == set(CATALOG_METRICS)
        assert len(messages) == EXPECTED_POINTS_PER_TICK
        forbidden = {
            "aqi",
            "throughput_cars_per_h",
            "hvac_load_pct",
            "lighting_ok",
            "fuel_system_ok",
        }
        assert keys.isdisjoint(forbidden)
    finally:
        db.close()


def test_normal_zones_keep_discretes_online_on_early_ticks() -> None:
    seed_all()
    db = SessionLocal()
    try:
        for sensor_id in (
            "SNS-SIG-A-01-signal_ok",
            "SNS-SIG-A-01-interlocking_ok",
            "SNS-TRAC-A-01-substation_online",
        ):
            db.query(Telemetry).filter(Telemetry.sensor_id == sensor_id).delete(
                synchronize_session=False
            )
        db.commit()

        sim = RailAssetSimulator(
            db, seed=42, mode=RailScenarioMode.MIXED, weather_enabled=False
        )
        for _ in range(8):
            sim.persist_tick()

        for sensor_id in (
            "SNS-SIG-A-01-signal_ok",
            "SNS-SIG-A-01-interlocking_ok",
            "SNS-TRAC-A-01-substation_online",
        ):
            rows = (
                db.query(Telemetry)
                .filter(Telemetry.sensor_id == sensor_id)
                .order_by(Telemetry.recorded_at.desc(), Telemetry.id.desc())
                .limit(8)
                .all()
            )
            assert len(rows) == 8
            assert all(float(r.value) == 1.0 for r in rows)

        assert sim.generator.zone_intensity("zone-a") == 0.0
        assert sim.generator.zone_intensity("zone-d") > sim.generator.zone_intensity(
            "zone-a"
        )
    finally:
        db.close()


def test_signal_ok_does_not_randomly_flip_each_tick_in_normal() -> None:
    gen = RailTelemetryGenerator(seed=99)
    ups: list[float] = []
    for _ in range(20):
        vals = gen.tick_metrics(
            asset_id="SIG-A-01",
            asset_type="signalling_cabin",
            zone_id="zone-a",
            behavior=ZoneRailBehavior.NORMAL,
            intensity=0.0,
            baselines={"power_draw_kw": 12.0},
        )
        ups.append(vals["signal_ok"])
    assert ups == [1.0] * 20
    assert gen.discrete_state("SIG-A-01", "signal_ok") == DiscretePathState.OK


def test_discrete_sticky_fault_under_strong_degrading() -> None:
    gen = RailTelemetryGenerator(seed=11)
    saw_fault = False
    for i in range(1, 40):
        intensity = min(1.0, FAULT_ENTER_INTENSITY + 0.01) if i >= 3 else min(1.0, 0.2 * i)
        gen.set_zone_intensity("zone-d", intensity)
        vals = gen.tick_metrics(
            asset_id="TRAC-D-01",
            asset_type="traction_substation",
            zone_id="zone-d",
            behavior=ZoneRailBehavior.STRONG_DEGRADING,
            intensity=gen.zone_intensity("zone-d"),
            baselines={
                "power_draw_kw": 195.0,
                "traction_load_pct": 62.0,
                "voltage_kv": 24.5,
            },
        )
        if vals["substation_online"] == 0.0:
            saw_fault = True
            break
    assert saw_fault
    assert gen.discrete_state("TRAC-D-01", "substation_online") in {
        DiscretePathState.FAULT,
        DiscretePathState.RECOVERING,
    }


def test_degrading_mode_drifts_continuous_metrics() -> None:
    """Continuous drift under DEGRADING — stay below FAULT_ENTER so offline collapse
    does not mask load/occupancy walks (substation_online=0 ×0.1 traction_load)."""
    gen = RailTelemetryGenerator(seed=11)
    loads: list[float] = []
    occupancies: list[float] = []
    for i in range(1, 16):
        # Cap under FAULT_ENTER_INTENSITY (0.82) so continuous drift is measurable.
        intensity = min(0.75, 0.05 * i)
        trac = gen.tick_metrics(
            asset_id="TRAC-C-01",
            asset_type="traction_substation",
            zone_id="zone-c",
            behavior=ZoneRailBehavior.DEGRADING,
            intensity=intensity,
            baselines={
                "power_draw_kw": 195.0,
                "traction_load_pct": 62.0,
                "voltage_kv": 24.5,
            },
        )
        sid = gen.tick_metrics(
            asset_id="SID-C-01",
            asset_type="freight_siding",
            zone_id="zone-c",
            behavior=ZoneRailBehavior.DEGRADING,
            intensity=intensity,
            baselines={"power_draw_kw": 7.0, "siding_occupancy_pct": 48.0},
        )
        loads.append(trac["traction_load_pct"])
        occupancies.append(sid["siding_occupancy_pct"])
        assert trac["substation_online"] == 1.0
    assert loads[-1] > loads[0]
    assert occupancies[-1] >= occupancies[0]


def test_per_type_metric_subsets_only() -> None:
    gen = RailTelemetryGenerator(seed=3)
    sig = gen.tick_metrics(
        asset_id="SIG-A-01",
        asset_type="signalling_cabin",
        zone_id="zone-a",
        behavior=ZoneRailBehavior.NORMAL,
        intensity=0.0,
        baselines={"power_draw_kw": 12.0},
    )
    assert set(sig.keys()) == set(ASSET_TYPE_METRICS["signalling_cabin"])
    assert "traction_load_pct" not in sig
    assert "siding_occupancy_pct" not in sig

    trac = gen.tick_metrics(
        asset_id="TRAC-A-01",
        asset_type="traction_substation",
        zone_id="zone-a",
        behavior=ZoneRailBehavior.NORMAL,
        intensity=0.0,
        baselines={
            "power_draw_kw": 180.0,
            "traction_load_pct": 55.0,
            "voltage_kv": 25.0,
        },
    )
    assert set(trac.keys()) == set(ASSET_TYPE_METRICS["traction_substation"])
    assert "signal_ok" not in trac


def test_no_nan_or_invalid_values() -> None:
    gen = RailTelemetryGenerator(seed=1)
    for i in range(30):
        intensity = min(1.0, 0.1 * i)
        vals = gen.tick_metrics(
            asset_id="TRAC-D-01",
            asset_type="traction_substation",
            zone_id="zone-d",
            behavior=ZoneRailBehavior.STRONG_DEGRADING,
            intensity=intensity,
            baselines={
                "power_draw_kw": 195.0,
                "traction_load_pct": 62.0,
                "voltage_kv": 24.5,
            },
        )
        assert set(vals.keys()) == set(ASSET_TYPE_METRICS["traction_substation"])
        for _key, value in vals.items():
            assert isinstance(value, float)
            assert math.isfinite(value)
            assert not math.isnan(value)
            if _key in {"substation_online"}:
                assert value in {0.0, 1.0}


def test_catalog_metrics_exact_seven() -> None:
    assert set(CATALOG_METRICS) == set(RAIL_METRICS.keys())
    assert "throughput_cars_per_h" not in CATALOG_METRICS


def test_provider_down_tick_still_succeeds_scenario_only() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = RailAssetSimulator(
            db, seed=5, mode=RailScenarioMode.MIXED, weather_enabled=True
        )
        with patch("app.simulator.rail.asset_simulator.WeatherService") as mock_cls:
            instance = MagicMock()
            instance.get_current.side_effect = WeatherUnavailableError(
                "open-meteo timeout"
            )
            mock_cls.return_value = instance
            count = sim.persist_tick()
        assert count == EXPECTED_POINTS_PER_TICK
        for zone_id in ("zone-a", "zone-b", "zone-c", "zone-d"):
            bias = sim._weather_bias_by_zone[zone_id]
            assert bias.source == "scenario_only"
            assert bias.siding_occupancy_boost == 0.0
            assert bias.signalling_stress == 0.0
            assert bias.power_factor == 1.0

        assets = db.query(Asset).filter(Asset.utility_kind == "rail").all()
        for asset in assets:
            # Weather path must not invent health; rules evaluate from telemetry only.
            assert 0.0 <= float(asset.health) <= 100.0
            assert "weather" not in str(dict(asset.profile or {}).get("assessment_kind") or "").lower()
    finally:
        db.close()


def test_open_meteo_success_applies_detectable_bias() -> None:
    """Mocked success applies bias without inventing railway weather products."""
    seed_all()
    db = SessionLocal()
    try:
        sim = RailAssetSimulator(
            db, seed=5, mode=RailScenarioMode.NORMAL, weather_enabled=True
        )
        fake = SimpleNamespace(
            wind_speed_kmh=54.0,
            precipitation_mm=6.0,
            weather_code=63,
        )
        with patch("app.simulator.rail.asset_simulator.WeatherService") as mock_cls:
            instance = MagicMock()
            instance.get_current.return_value = fake
            mock_cls.return_value = instance
            sim.refresh_weather_bias()

        bias = sim._weather_bias_by_zone["zone-a"]
        assert bias.source == "open_meteo"
        assert bias.siding_occupancy_boost > 0.0
        assert bias.signalling_stress > 0.0

        gen = RailTelemetryGenerator(seed=21)
        wet = gen.tick_metrics(
            asset_id="SID-BIAS",
            asset_type="freight_siding",
            zone_id="zone-a",
            behavior=ZoneRailBehavior.NORMAL,
            intensity=0.0,
            baselines={"power_draw_kw": 6.0, "siding_occupancy_pct": 40.0},
            weather_bias=bias,
        )
        gen2 = RailTelemetryGenerator(seed=21)
        plain = gen2.tick_metrics(
            asset_id="SID-BIAS",
            asset_type="freight_siding",
            zone_id="zone-a",
            behavior=ZoneRailBehavior.NORMAL,
            intensity=0.0,
            baselines={"power_draw_kw": 6.0, "siding_occupancy_pct": 40.0},
            weather_bias=WeatherBias(source="scenario_only"),
        )
        assert wet["siding_occupancy_pct"] > plain["siding_occupancy_pct"]
    finally:
        db.close()


def test_bias_from_current_precip_raises_siding() -> None:
    clear = _bias_from_current(
        SimpleNamespace(wind_speed_kmh=18.0, precipitation_mm=0.0, weather_code=0)
    )
    wet = _bias_from_current(
        SimpleNamespace(wind_speed_kmh=18.0, precipitation_mm=8.0, weather_code=65)
    )
    assert wet.siding_occupancy_boost > clear.siding_occupancy_boost
    assert wet.signalling_stress > clear.signalling_stress
    assert wet.source == "open_meteo"


def test_persist_tick_writes_telemetry_and_profile_mirrors() -> None:
    """U4.3/U4.4: persist_tick writes 36 points + profile mirrors; post-tick evaluate."""
    seed_all()
    db = SessionLocal()
    try:
        sim = RailAssetSimulator(
            db, seed=3, mode=RailScenarioMode.MIXED, weather_enabled=False
        )
        count = sim.persist_tick()
        assert count == EXPECTED_POINTS_PER_TICK
        after = db.query(Asset).filter(Asset.utility_kind == "rail").all()
        assert len(after) == 12
        for asset in after:
            profile = dict(asset.profile or {})
            keys = ASSET_TYPE_METRICS[asset.type]
            assert any(k in profile for k in keys)
            assert profile.get("assessment_kind") == "rule_based_condition_assessment"
            assert profile.get("condition") in {
                "healthy",
                "warning",
                "high_risk",
                "critical",
                "unavailable",
            }
            assert 0.0 <= float(asset.health) <= 100.0
    finally:
        db.close()


def test_peer_simulator_modules_still_importable() -> None:
    from app.simulator.airport.asset_simulator import AirportAssetSimulator
    from app.simulator.buildings.asset_simulator import BuildingsAssetSimulator
    from app.simulator.renewables.asset_simulator import RenewablesAssetSimulator

    assert AirportAssetSimulator is not None
    assert BuildingsAssetSimulator is not None
    assert RenewablesAssetSimulator is not None
