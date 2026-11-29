"""U1.2 — Buildings asset/sensor seed foundation."""

from __future__ import annotations

from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Asset, Sensor, Utility, Zone
from app.utilities.buildings.metrics import ASSET_TYPE_METRICS, BUILDINGS_METRICS
from app.utilities.buildings.seed_catalog import (
    BUILDINGS_ASSET_IDS,
    BUILDINGS_ASSETS,
    BUILDINGS_UTILITY,
)
from app.utilities.communications.seed_catalog import (
    COMMUNICATIONS_ASSET_IDS,
    COMMUNICATIONS_ASSETS,
)
from app.utilities.gas.seed_catalog import GAS_ASSET_IDS, GAS_ASSETS
from app.utilities.power.seed_catalog import POWER_ASSET_IDS, POWER_ASSETS
from app.utilities.road.seed_catalog import ROAD_ASSET_IDS, ROAD_ASSETS
from app.utilities.water.seed_catalog import WATER_ASSETS, ZONES

EXPECTED_BUILDINGS_TYPES = {
    "admin_block",
    "hvac_plant",
    "fire_system",
    "utility_block",
}
EXPECTED_ZONES = {"zone-a", "zone-b", "zone-c", "zone-d"}
EXPECTED_TYPE_SUBSETS = {
    "admin_block": {"space_temp_c", "power_draw_kw", "service_up"},
    "hvac_plant": {"space_temp_c", "hvac_load_pct", "power_draw_kw"},
    "fire_system": {"fire_panel_ok", "power_draw_kw"},
    "utility_block": {"service_up", "power_draw_kw"},
}
# (admin 3 + hvac 3 + fire 2 + util 2) × 4 zones = 40
EXPECTED_BUILDINGS_SENSOR_COUNT = (3 + 3 + 2 + 2) * 4


def test_buildings_seed_catalog_imports_and_shape() -> None:
    assert BUILDINGS_UTILITY["kind"] == "buildings"
    assert BUILDINGS_UTILITY["id"] == "util-buildings-01"
    assert len(BUILDINGS_ASSETS) == 16
    assert {a["id"] for a in BUILDINGS_ASSETS} == set(BUILDINGS_ASSET_IDS)
    assert len(BUILDINGS_ASSET_IDS) == len(set(BUILDINGS_ASSET_IDS))
    assert all(a["utility_kind"] == "buildings" for a in BUILDINGS_ASSETS)
    assert {a["zone_id"] for a in BUILDINGS_ASSETS} == EXPECTED_ZONES
    assert {a["type"] for a in BUILDINGS_ASSETS} == EXPECTED_BUILDINGS_TYPES

    for zone_id in EXPECTED_ZONES:
        in_zone = [a for a in BUILDINGS_ASSETS if a["zone_id"] == zone_id]
        assert len(in_zone) == 4
        assert {a["type"] for a in in_zone} == EXPECTED_BUILDINGS_TYPES

    for asset_type, expected in EXPECTED_TYPE_SUBSETS.items():
        assert set(ASSET_TYPE_METRICS[asset_type]) == expected

    # IDs must not collide with Water/Power/Gas/Communications/Road.
    assert set(BUILDINGS_ASSET_IDS).isdisjoint({a["id"] for a in WATER_ASSETS})
    assert set(BUILDINGS_ASSET_IDS).isdisjoint(set(POWER_ASSET_IDS))
    assert set(BUILDINGS_ASSET_IDS).isdisjoint(set(GAS_ASSET_IDS))
    assert set(BUILDINGS_ASSET_IDS).isdisjoint(set(COMMUNICATIONS_ASSET_IDS))
    assert set(BUILDINGS_ASSET_IDS).isdisjoint(set(ROAD_ASSET_IDS))

    catalog_zone_ids = {z["id"] for z in ZONES}
    assert EXPECTED_ZONES <= catalog_zone_ids
    for asset in BUILDINGS_ASSETS:
        assert asset["zone_id"] in catalog_zone_ids
        assert isinstance(asset["latitude"], float)
        assert isinstance(asset["longitude"], float)
        assert asset["status"] == "operational"
        assert asset["health"] == 100.0


def test_buildings_seed_persists_assets_and_sensors() -> None:
    seed_all()
    db = SessionLocal()
    try:
        util = db.get(Utility, BUILDINGS_UTILITY["id"])
        assert util is not None
        assert util.kind == "buildings"
        assert util.enabled is True

        assets = db.query(Asset).filter(Asset.utility_kind == "buildings").all()
        assert len(assets) == 16
        assert {a.id for a in assets} == set(BUILDINGS_ASSET_IDS)
        assert {a.type for a in assets} == EXPECTED_BUILDINGS_TYPES
        assert {a.zone_id for a in assets} == EXPECTED_ZONES
        assert all(a.utility_kind == "buildings" for a in assets)

        for zone_id in EXPECTED_ZONES:
            in_zone = [a for a in assets if a.zone_id == zone_id]
            assert len(in_zone) == 4
            assert {a.type for a in in_zone} == EXPECTED_BUILDINGS_TYPES
            assert all(
                isinstance(a.latitude, float) and isinstance(a.longitude, float)
                for a in in_zone
            )

        sensor_ids: list[str] = []
        sensor_total = 0
        for asset in assets:
            expected = set(ASSET_TYPE_METRICS[asset.type])
            assert expected == EXPECTED_TYPE_SUBSETS[asset.type]
            sensors = db.query(Sensor).filter(Sensor.asset_id == asset.id).all()
            keys = {s.metric_key for s in sensors}
            assert keys == expected
            sensor_total += len(sensors)
            for sensor in sensors:
                assert sensor.id == f"SNS-{asset.id}-{sensor.metric_key}"
                assert sensor.unit == BUILDINGS_METRICS[sensor.metric_key]["unit"]
                sensor_ids.append(sensor.id)

        assert sensor_total == EXPECTED_BUILDINGS_SENSOR_COUNT
        assert len(sensor_ids) == len(set(sensor_ids))

        for zone_id in EXPECTED_ZONES:
            zone = db.get(Zone, zone_id)
            assert zone is not None
            assert "buildings" in (zone.utility_kinds or [])
    finally:
        db.close()


def test_buildings_seed_idempotent_and_other_utilities_intact() -> None:
    first = seed_all()
    second = seed_all()
    from app.utilities.airport.seed_catalog import AIRPORT_ASSETS
    from app.utilities.rail.seed_catalog import RAIL_ASSETS
    from app.utilities.renewables.seed_catalog import RENEWABLES_ASSETS

    assert first["utilities"] == 9
    assert second["utilities"] == 9
    expected_assets = (
        len(WATER_ASSETS)
        + len(POWER_ASSETS)
        + len(GAS_ASSETS)
        + len(COMMUNICATIONS_ASSETS)
        + len(ROAD_ASSETS)
        + len(BUILDINGS_ASSETS)
        + len(RENEWABLES_ASSETS)
        + len(AIRPORT_ASSETS)
        + len(RAIL_ASSETS)
    )
    assert first["assets"] == expected_assets
    assert second["assets"] == first["assets"]
    assert first["sensors"] == second["sensors"]

    db = SessionLocal()
    try:
        assert db.query(Asset).filter(Asset.utility_kind == "water").count() == len(
            WATER_ASSETS
        )
        assert db.query(Asset).filter(Asset.utility_kind == "power").count() == len(
            POWER_ASSETS
        )
        assert db.query(Asset).filter(Asset.utility_kind == "gas").count() == len(GAS_ASSETS)
        assert (
            db.query(Asset).filter(Asset.utility_kind == "communications").count() == 8
        )
        assert db.query(Asset).filter(Asset.utility_kind == "road").count() == 8
        assert db.query(Asset).filter(Asset.utility_kind == "buildings").count() == 16
        assert {
            a.id for a in db.query(Asset).filter(Asset.utility_kind == "buildings")
        } == set(BUILDINGS_ASSET_IDS)
        buildings_sensors = (
            db.query(Sensor)
            .join(Asset, Sensor.asset_id == Asset.id)
            .filter(Asset.utility_kind == "buildings")
            .count()
        )
        assert buildings_sensors == EXPECTED_BUILDINGS_SENSOR_COUNT
    finally:
        db.close()
