"""U1.1 — Buildings plugin registration + metric catalog foundation."""

from __future__ import annotations

from app.domain.enums import UtilityKind
from app.utilities.buildings.metrics import (
    ASSET_TYPE_METRICS,
    BUILDINGS_METRICS,
    PROFILE_FIELD_BY_METRIC,
    catalog,
)
from app.utilities.buildings.plugin import BuildingsPlugin
from app.utilities.communications.plugin import CommunicationsPlugin
from app.utilities.gas.plugin import GasPlugin
from app.utilities.power.plugin import PowerPlugin
from app.utilities.registry import bootstrap_plugins, registry
from app.utilities.road.plugin import RoadPlugin
from app.utilities.water.plugin import WaterPlugin

EXPECTED_BUILDINGS_TYPES = {
    "admin_block",
    "hvac_plant",
    "fire_system",
    "utility_block",
}
EXPECTED_BUILDINGS_METRICS = {
    "space_temp_c",
    "hvac_load_pct",
    "power_draw_kw",
    "fire_panel_ok",
    "service_up",
}
EXPECTED_TYPE_SUBSETS = {
    "admin_block": {"space_temp_c", "power_draw_kw", "service_up"},
    "hvac_plant": {"space_temp_c", "hvac_load_pct", "power_draw_kw"},
    "fire_system": {"fire_panel_ok", "power_draw_kw"},
    "utility_block": {"service_up", "power_draw_kw"},
}


def test_buildings_plugin_imports_and_kind() -> None:
    plugin = BuildingsPlugin()
    assert plugin.kind == UtilityKind.BUILDINGS.value
    assert plugin.kind == "buildings"
    assert plugin.display_name == "Buildings"
    assert set(plugin.asset_types()) == EXPECTED_BUILDINGS_TYPES


def test_buildings_metric_catalog_exact_five() -> None:
    rows = catalog()
    keys = [row["key"] for row in rows]
    assert len(keys) == 5
    assert len(set(keys)) == 5
    assert set(keys) == EXPECTED_BUILDINGS_METRICS
    assert set(BUILDINGS_METRICS.keys()) == EXPECTED_BUILDINGS_METRICS

    by_key = {row["key"]: row for row in rows}
    assert by_key["space_temp_c"]["unit"] == "°C"
    assert by_key["hvac_load_pct"]["unit"] == "%"
    assert by_key["power_draw_kw"]["unit"] == "kW"
    assert by_key["fire_panel_ok"]["unit"] == "0-1"
    assert by_key["service_up"]["unit"] == "0-1"

    assert set(ASSET_TYPE_METRICS.keys()) == EXPECTED_BUILDINGS_TYPES
    for asset_type, expected in EXPECTED_TYPE_SUBSETS.items():
        assert set(ASSET_TYPE_METRICS[asset_type]) == expected, asset_type
    assert set(PROFILE_FIELD_BY_METRIC.keys()) == EXPECTED_BUILDINGS_METRICS


def test_bootstrap_registers_buildings() -> None:
    bootstrap_plugins(
        ["water", "power", "gas", "communications", "road", "buildings"]
    )
    assert set(registry.kinds()) >= {
        "water",
        "power",
        "gas",
        "communications",
        "road",
        "buildings",
    }
    plugin = registry.get("buildings")
    assert isinstance(plugin, BuildingsPlugin)
    keys = {row["key"] for row in plugin.metric_catalog()}
    assert keys == EXPECTED_BUILDINGS_METRICS


def test_existing_five_plugins_still_import() -> None:
    assert WaterPlugin().kind == UtilityKind.WATER.value
    assert PowerPlugin().kind == UtilityKind.POWER.value
    assert GasPlugin().kind == UtilityKind.GAS.value
    assert CommunicationsPlugin().kind == UtilityKind.COMMUNICATIONS.value
    assert RoadPlugin().kind == UtilityKind.ROAD.value
    assert set(WaterPlugin().asset_types())
    assert set(PowerPlugin().asset_types())
    assert set(GasPlugin().asset_types())
    assert set(CommunicationsPlugin().asset_types())
    assert set(RoadPlugin().asset_types())
