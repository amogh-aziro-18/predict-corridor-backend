"""U1.3 — Buildings simulator temporal telemetry + sticky discrete FSMs."""

from __future__ import annotations

import math

from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Asset, Telemetry
from app.simulator.buildings.asset_simulator import BuildingsAssetSimulator
from app.simulator.buildings.scenarios import (
    MIXED_ZONE_BEHAVIOR,
    BuildingsScenarioMode,
    ZoneBuildingsBehavior,
    resolve_zone_behavior,
)
from app.simulator.buildings.telemetry_generator import (
    CATALOG_METRICS,
    FAULT_ENTER_INTENSITY,
    BuildingsTelemetryGenerator,
    DiscretePathState,
)
from app.utilities.buildings.metrics import ASSET_TYPE_METRICS, BUILDINGS_METRICS
from app.utilities.buildings.seed_catalog import BUILDINGS_ASSET_IDS

# (admin 3 + hvac 3 + fire 2 + util 2) × 4 zones
EXPECTED_POINTS_PER_TICK = 40


def test_mixed_zone_behavior_mapping() -> None:
    assert (
        resolve_zone_behavior(BuildingsScenarioMode.MIXED, "zone-a")
        == ZoneBuildingsBehavior.NORMAL
    )
    assert (
        resolve_zone_behavior(BuildingsScenarioMode.MIXED, "zone-b")
        == ZoneBuildingsBehavior.NORMAL
    )
    assert (
        resolve_zone_behavior(BuildingsScenarioMode.MIXED, "zone-c")
        == ZoneBuildingsBehavior.DEGRADING
    )
    assert (
        resolve_zone_behavior(BuildingsScenarioMode.MIXED, "zone-d")
        == ZoneBuildingsBehavior.STRONG_DEGRADING
    )
    assert set(MIXED_ZONE_BEHAVIOR.keys()) == {"zone-a", "zone-b", "zone-c", "zone-d"}


def test_all_sixteen_seeded_buildings_assets_simulate() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = BuildingsAssetSimulator(db, seed=42, mode=BuildingsScenarioMode.NORMAL)
        count = sim.persist_tick()
        assert count == EXPECTED_POINTS_PER_TICK

        assets = db.query(Asset).filter(Asset.utility_kind == "buildings").all()
        assert {a.id for a in assets} == set(BUILDINGS_ASSET_IDS)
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
            assert keys <= set(BUILDINGS_METRICS.keys())
    finally:
        db.close()


def test_only_buildings_metric_keys_generated() -> None:
    seed_all()
    db = SessionLocal()
    try:
        sim = BuildingsAssetSimulator(db, seed=7, mode=BuildingsScenarioMode.MIXED)
        messages = sim.run_once_json()
        keys = {m["payload"]["metric_key"] for m in messages}
        assert keys == set(CATALOG_METRICS)
        assert len(messages) == EXPECTED_POINTS_PER_TICK
        forbidden = {"occupancy", "co2_ppm", "humidity", "baCnet", "link_up"}
        assert keys.isdisjoint(forbidden)
    finally:
        db.close()


def test_normal_zones_keep_discrete_ok_on_early_ticks() -> None:
    seed_all()
    db = SessionLocal()
    try:
        # Clear shared-DB history for these sensors so assertions cover this run.
        for sensor_id in (
            "SNS-ADM-A-01-service_up",
            "SNS-FIRE-A-01-fire_panel_ok",
            "SNS-UTIL-B-01-service_up",
        ):
            db.query(Telemetry).filter(Telemetry.sensor_id == sensor_id).delete(
                synchronize_session=False
            )
        db.commit()

        sim = BuildingsAssetSimulator(db, seed=42, mode=BuildingsScenarioMode.MIXED)
        for _ in range(8):
            sim.persist_tick()

        for sensor_id in (
            "SNS-ADM-A-01-service_up",
            "SNS-FIRE-A-01-fire_panel_ok",
            "SNS-UTIL-B-01-service_up",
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


def test_service_up_does_not_randomly_flip_each_tick_in_normal() -> None:
    gen = BuildingsTelemetryGenerator(seed=99)
    ups: list[float] = []
    for _ in range(20):
        vals = gen.tick_metrics(
            asset_id="ADM-A-01",
            asset_type="admin_block",
            zone_id="zone-a",
            behavior=ZoneBuildingsBehavior.NORMAL,
            intensity=0.0,
            baselines={"space_temp_c": 24.0, "power_draw_kw": 45.0},
        )
        ups.append(vals["service_up"])
    assert ups == [1.0] * 20
    assert gen.service_state("ADM-A-01") == DiscretePathState.OK


def test_fire_panel_sticky_fault_under_degrading() -> None:
    gen = BuildingsTelemetryGenerator(seed=11)
    saw_fault = False
    for i in range(1, 40):
        intensity = min(1.0, FAULT_ENTER_INTENSITY + 0.01) if i >= 3 else min(1.0, 0.2 * i)
        gen.set_zone_intensity("zone-c", intensity)
        vals = gen.tick_metrics(
            asset_id="FIRE-C-01",
            asset_type="fire_system",
            zone_id="zone-c",
            behavior=ZoneBuildingsBehavior.DEGRADING,
            intensity=gen.zone_intensity("zone-c"),
            baselines={"power_draw_kw": 3.5},
        )
        if vals["fire_panel_ok"] == 0.0:
            saw_fault = True
            break
    assert saw_fault
    assert gen.fire_state("FIRE-C-01") in {
        DiscretePathState.FAULT,
        DiscretePathState.RECOVERING,
    }


def test_degrading_mode_drifts_continuous_metrics() -> None:
    gen = BuildingsTelemetryGenerator(seed=11)
    temps: list[float] = []
    loads: list[float] = []
    for i in range(1, 16):
        intensity = min(1.0, 0.08 * i)
        vals = gen.tick_metrics(
            asset_id="HVAC-C-01",
            asset_type="hvac_plant",
            zone_id="zone-c",
            behavior=ZoneBuildingsBehavior.DEGRADING,
            intensity=intensity,
            baselines={
                "space_temp_c": 26.0,
                "hvac_load_pct": 72.0,
                "power_draw_kw": 150.0,
            },
        )
        temps.append(vals["space_temp_c"])
        loads.append(vals["hvac_load_pct"])
    assert temps[-1] > temps[0]
    assert loads[-1] >= loads[0]


def test_per_type_metric_subsets_only() -> None:
    gen = BuildingsTelemetryGenerator(seed=3)
    admin = gen.tick_metrics(
        asset_id="ADM-A-01",
        asset_type="admin_block",
        zone_id="zone-a",
        behavior=ZoneBuildingsBehavior.NORMAL,
        intensity=0.0,
        baselines={"space_temp_c": 24.0, "power_draw_kw": 45.0},
    )
    assert set(admin.keys()) == set(ASSET_TYPE_METRICS["admin_block"])
    assert "hvac_load_pct" not in admin
    assert "fire_panel_ok" not in admin

    fire = gen.tick_metrics(
        asset_id="FIRE-A-01",
        asset_type="fire_system",
        zone_id="zone-a",
        behavior=ZoneBuildingsBehavior.NORMAL,
        intensity=0.0,
        baselines={"power_draw_kw": 2.5},
    )
    assert set(fire.keys()) == set(ASSET_TYPE_METRICS["fire_system"])
    assert "service_up" not in fire


def test_no_nan_or_invalid_values() -> None:
    gen = BuildingsTelemetryGenerator(seed=1)
    for i in range(30):
        intensity = min(1.0, 0.1 * i)
        vals = gen.tick_metrics(
            asset_id="HVAC-D-01",
            asset_type="hvac_plant",
            zone_id="zone-d",
            behavior=ZoneBuildingsBehavior.STRONG_DEGRADING,
            intensity=intensity,
            baselines={
                "space_temp_c": 26.0,
                "hvac_load_pct": 72.0,
                "power_draw_kw": 150.0,
            },
        )
        assert set(vals.keys()) == set(ASSET_TYPE_METRICS["hvac_plant"])
        for _key, value in vals.items():
            assert isinstance(value, float)
            assert math.isfinite(value)
            assert not math.isnan(value)


def test_catalog_metrics_exact_five() -> None:
    assert set(CATALOG_METRICS) == set(BUILDINGS_METRICS.keys())


def test_peer_simulator_modules_still_importable() -> None:
    from app.simulator.communications.asset_simulator import CommunicationsAssetSimulator
    from app.simulator.gas.asset_simulator import GasAssetSimulator
    from app.simulator.road.asset_simulator import RoadAssetSimulator

    assert CommunicationsAssetSimulator is not None
    assert GasAssetSimulator is not None
    assert RoadAssetSimulator is not None
