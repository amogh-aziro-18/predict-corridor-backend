"""Phase R2 — Road asset/sensor seed foundation."""

from __future__ import annotations

from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Asset, Sensor, Utility, Zone
from app.utilities.communications.seed_catalog import COMMUNICATIONS_ASSET_IDS, COMMUNICATIONS_ASSETS
from app.utilities.gas.seed_catalog import GAS_ASSET_IDS, GAS_ASSETS
from app.utilities.power.seed_catalog import POWER_ASSET_IDS, POWER_ASSETS
from app.utilities.road.metrics import ASSET_TYPE_METRICS, ROAD_METRICS
from app.utilities.buildings.seed_catalog import BUILDINGS_ASSETS
from app.utilities.road.seed_catalog import ROAD_ASSET_IDS, ROAD_ASSETS, ROAD_UTILITY
from app.utilities.water.seed_catalog import WATER_ASSETS, ZONES

EXPECTED_ROAD_TYPES = {"road_segment", "junction"}
EXPECTED_ZONES = {"zone-a", "zone-b", "zone-c", "zone-d"}
EXPECTED_SEGMENT_METRICS = {
    "avg_speed_kmh",
    "traffic_volume_vph",
    "congestion_index",
    "surface_condition_index",
    "lane_availability",
}
EXPECTED_JUNCTION_METRICS = {"lane_availability"}
EXPECTED_ROAD_SENSOR_COUNT = (4 * 5) + (4 * 1)  # segments + junctions


def test_road_seed_catalog_imports_and_shape() -> None:
    assert ROAD_UTILITY["kind"] == "road"
    assert ROAD_UTILITY["id"] == "util-road-01"
    assert len(ROAD_ASSETS) == 8
    assert {a["id"] for a in ROAD_ASSETS} == set(ROAD_ASSET_IDS)
    assert len(ROAD_ASSET_IDS) == len(set(ROAD_ASSET_IDS))
    assert all(a["utility_kind"] == "road" for a in ROAD_ASSETS)
    assert {a["zone_id"] for a in ROAD_ASSETS} == EXPECTED_ZONES
    assert {a["type"] for a in ROAD_ASSETS} == EXPECTED_ROAD_TYPES

    for zone_id in EXPECTED_ZONES:
        in_zone = [a for a in ROAD_ASSETS if a["zone_id"] == zone_id]
        assert len(in_zone) == 2
        assert {a["type"] for a in in_zone} == EXPECTED_ROAD_TYPES

    assert set(ASSET_TYPE_METRICS["road_segment"]) == EXPECTED_SEGMENT_METRICS
    assert set(ASSET_TYPE_METRICS["junction"]) == EXPECTED_JUNCTION_METRICS

    # IDs must not collide with Water/Power/Gas/Communications.
    assert set(ROAD_ASSET_IDS).isdisjoint({a["id"] for a in WATER_ASSETS})
    assert set(ROAD_ASSET_IDS).isdisjoint(set(POWER_ASSET_IDS))
    assert set(ROAD_ASSET_IDS).isdisjoint(set(GAS_ASSET_IDS))
    assert set(ROAD_ASSET_IDS).isdisjoint(set(COMMUNICATIONS_ASSET_IDS))

    catalog_zone_ids = {z["id"] for z in ZONES}
    assert EXPECTED_ZONES <= catalog_zone_ids
    for asset in ROAD_ASSETS:
        assert asset["zone_id"] in catalog_zone_ids
        assert isinstance(asset["latitude"], float)
        assert isinstance(asset["longitude"], float)


def test_road_seed_persists_assets_and_sensors() -> None:
    seed_all()
    db = SessionLocal()
    try:
        util = db.get(Utility, ROAD_UTILITY["id"])
        assert util is not None
        assert util.kind == "road"
        assert util.enabled is True

        assets = db.query(Asset).filter(Asset.utility_kind == "road").all()
        assert len(assets) == 8
        assert {a.id for a in assets} == set(ROAD_ASSET_IDS)
        assert {a.type for a in assets} == EXPECTED_ROAD_TYPES
        assert {a.zone_id for a in assets} == EXPECTED_ZONES
        assert all(a.utility_kind == "road" for a in assets)

        for zone_id in EXPECTED_ZONES:
            in_zone = [a for a in assets if a.zone_id == zone_id]
            assert len(in_zone) == 2
            assert {a.type for a in in_zone} == EXPECTED_ROAD_TYPES
            assert all(
                isinstance(a.latitude, float) and isinstance(a.longitude, float)
                for a in in_zone
            )

        sensor_ids: list[str] = []
        sensor_total = 0
        for asset in assets:
            expected = set(ASSET_TYPE_METRICS[asset.type])
            if asset.type == "road_segment":
                assert expected == EXPECTED_SEGMENT_METRICS
            else:
                assert expected == EXPECTED_JUNCTION_METRICS
            sensors = db.query(Sensor).filter(Sensor.asset_id == asset.id).all()
            keys = {s.metric_key for s in sensors}
            assert keys == expected
            sensor_total += len(sensors)
            for sensor in sensors:
                assert sensor.id == f"SNS-{asset.id}-{sensor.metric_key}"
                assert sensor.unit == ROAD_METRICS[sensor.metric_key]["unit"]
                sensor_ids.append(sensor.id)

        assert sensor_total == EXPECTED_ROAD_SENSOR_COUNT
        assert len(sensor_ids) == len(set(sensor_ids))

        for zone_id in EXPECTED_ZONES:
            zone = db.get(Zone, zone_id)
            assert zone is not None
            assert "road" in (zone.utility_kinds or [])
    finally:
        db.close()


def test_road_seed_idempotent_and_other_utilities_intact() -> None:
    from app.utilities.airport.seed_catalog import AIRPORT_ASSETS
    from app.utilities.rail.seed_catalog import RAIL_ASSETS
    from app.utilities.renewables.seed_catalog import RENEWABLES_ASSETS

    first = seed_all()
    second = seed_all()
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
        assert {a.id for a in db.query(Asset).filter(Asset.utility_kind == "road")} == set(
            ROAD_ASSET_IDS
        )
        road_sensors = (
            db.query(Sensor)
            .join(Asset, Sensor.asset_id == Asset.id)
            .filter(Asset.utility_kind == "road")
            .count()
        )
        assert road_sensors == EXPECTED_ROAD_SENSOR_COUNT
    finally:
        db.close()
