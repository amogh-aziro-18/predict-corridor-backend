"""Phase R1 — Road plugin registration + metric catalog foundation."""

from __future__ import annotations

from app.domain.enums import UtilityKind
from app.utilities.communications.plugin import CommunicationsPlugin
from app.utilities.gas.plugin import GasPlugin
from app.utilities.power.plugin import PowerPlugin
from app.utilities.registry import UtilityRegistry, bootstrap_plugins, registry
from app.utilities.road.metrics import (
    ASSET_TYPE_METRICS,
    PROFILE_FIELD_BY_METRIC,
    ROAD_METRICS,
    catalog,
)
from app.utilities.road.plugin import RoadPlugin
from app.utilities.water.plugin import WaterPlugin

EXPECTED_ROAD_TYPES = {"road_segment", "junction"}
EXPECTED_ROAD_METRICS = {
    "avg_speed_kmh",
    "traffic_volume_vph",
    "congestion_index",
    "surface_condition_index",
    "lane_availability",
}
EXPECTED_SEGMENT_METRICS = set(EXPECTED_ROAD_METRICS)
EXPECTED_JUNCTION_METRICS = {"lane_availability"}


def test_road_plugin_imports_and_kind() -> None:
    plugin = RoadPlugin()
    assert plugin.kind == UtilityKind.ROAD.value
    assert plugin.kind == "road"
    assert plugin.display_name == "Road"
    assert set(plugin.asset_types()) == EXPECTED_ROAD_TYPES


def test_road_metric_catalog_exact_five() -> None:
    rows = catalog()
    keys = [row["key"] for row in rows]
    assert len(keys) == 5
    assert len(set(keys)) == 5
    assert set(keys) == EXPECTED_ROAD_METRICS
    assert set(ROAD_METRICS.keys()) == EXPECTED_ROAD_METRICS

    by_key = {row["key"]: row for row in rows}
    assert by_key["avg_speed_kmh"]["unit"] == "km/h"
    assert by_key["traffic_volume_vph"]["unit"] == "vehicles/hour"
    assert by_key["congestion_index"]["unit"] == "0-1"
    assert by_key["surface_condition_index"]["unit"] == "0-100"
    assert by_key["lane_availability"]["unit"] == "0-1"

    assert set(ASSET_TYPE_METRICS.keys()) == EXPECTED_ROAD_TYPES
    assert set(ASSET_TYPE_METRICS["road_segment"]) == EXPECTED_SEGMENT_METRICS
    assert set(ASSET_TYPE_METRICS["junction"]) == EXPECTED_JUNCTION_METRICS
    assert set(PROFILE_FIELD_BY_METRIC.keys()) == EXPECTED_ROAD_METRICS


def test_road_plugin_metric_catalog_and_noop_telemetry() -> None:
    plugin = RoadPlugin()
    keys = {row["key"] for row in plugin.metric_catalog()}
    assert keys == EXPECTED_ROAD_METRICS
    assert plugin.validate_profile({"nominal_avg_speed_kmh": 45.0}) == {
        "nominal_avg_speed_kmh": 45.0
    }
    assert plugin.process_telemetry({"metric_key": "avg_speed_kmh", "value": 40.0}) is None


def test_bootstrap_registers_road_when_enabled() -> None:
    bootstrap_plugins(["water", "power", "gas", "communications", "road"])
    assert set(registry.kinds()) >= {
        "water",
        "power",
        "gas",
        "communications",
        "road",
    }
    plugin = registry.get("road")
    assert isinstance(plugin, RoadPlugin)
    keys = {row["key"] for row in plugin.metric_catalog()}
    assert keys == EXPECTED_ROAD_METRICS


def test_bootstrap_without_road_leaves_existing_kinds() -> None:
    """Enabling only the prior four utilities must not require Road."""
    local = UtilityRegistry()
    local.register(WaterPlugin())
    local.register(PowerPlugin())
    local.register(GasPlugin())
    local.register(CommunicationsPlugin())
    assert "road" not in local.kinds()
    assert set(local.kinds()) == {"communications", "gas", "power", "water"}


def test_existing_utility_plugins_still_import() -> None:
    assert WaterPlugin().kind == UtilityKind.WATER.value
    assert PowerPlugin().kind == UtilityKind.POWER.value
    assert GasPlugin().kind == UtilityKind.GAS.value
    assert CommunicationsPlugin().kind == UtilityKind.COMMUNICATIONS.value
    assert set(WaterPlugin().asset_types())
    assert set(PowerPlugin().asset_types())
    assert set(GasPlugin().asset_types())
    assert set(CommunicationsPlugin().asset_types())
