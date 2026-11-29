"""U4.1 — Rail plugin registration + metric catalog foundation."""

from __future__ import annotations

import logging

from app.domain.enums import UtilityKind
from app.utilities.airport.plugin import AirportPlugin
from app.utilities.rail.metrics import (
    ASSET_TYPE_METRICS,
    PROFILE_FIELD_BY_METRIC,
    RAIL_METRICS,
    catalog,
    metrics_for_asset_type,
)
from app.utilities.rail.plugin import RailPlugin
from app.utilities.registry import bootstrap_plugins, registry
from app.utilities.renewables.plugin import RenewablesPlugin

EXPECTED_RAIL_TYPES = {
    "signalling_cabin",
    "traction_substation",
    "freight_siding",
}
EXPECTED_RAIL_METRICS = {
    "power_draw_kw",
    "signal_ok",
    "interlocking_ok",
    "traction_load_pct",
    "voltage_kv",
    "substation_online",
    "siding_occupancy_pct",
}
EXPECTED_TYPE_SUBSETS = {
    "signalling_cabin": {
        "power_draw_kw",
        "signal_ok",
        "interlocking_ok",
    },
    "traction_substation": {
        "power_draw_kw",
        "traction_load_pct",
        "voltage_kv",
        "substation_online",
    },
    "freight_siding": {
        "power_draw_kw",
        "siding_occupancy_pct",
    },
}


def test_rail_plugin_imports_and_kind() -> None:
    plugin = RailPlugin()
    assert plugin.kind == UtilityKind.RAIL.value
    assert plugin.kind == "rail"
    assert plugin.display_name == "Rail"
    assert set(plugin.asset_types()) == EXPECTED_RAIL_TYPES
    assert plugin.validate_profile({"x": 1}) == {"x": 1}
    assert plugin.process_telemetry({"metric_key": "signal_ok"}) is None


def test_rail_metric_catalog_exact_seven() -> None:
    rows = catalog()
    keys = [row["key"] for row in rows]
    assert len(keys) == 7
    assert len(set(keys)) == 7
    assert set(keys) == EXPECTED_RAIL_METRICS
    assert set(RAIL_METRICS.keys()) == EXPECTED_RAIL_METRICS
    assert "throughput_cars_per_h" not in keys
    assert "throughput_cars_per_h" not in RAIL_METRICS

    by_key = {row["key"]: row for row in rows}
    assert by_key["power_draw_kw"]["unit"] == "kW"
    assert by_key["signal_ok"]["unit"] == "0-1"
    assert by_key["interlocking_ok"]["unit"] == "0-1"
    assert by_key["traction_load_pct"]["unit"] == "%"
    assert by_key["voltage_kv"]["unit"] == "kV"
    assert by_key["substation_online"]["unit"] == "0-1"
    assert by_key["siding_occupancy_pct"]["unit"] == "%"

    assert set(ASSET_TYPE_METRICS.keys()) == EXPECTED_RAIL_TYPES
    for asset_type, expected in EXPECTED_TYPE_SUBSETS.items():
        assert set(ASSET_TYPE_METRICS[asset_type]) == expected, asset_type
        subset_keys = {row["key"] for row in metrics_for_asset_type(asset_type)}
        assert subset_keys == expected, asset_type
    assert set(PROFILE_FIELD_BY_METRIC.keys()) == EXPECTED_RAIL_METRICS


def test_bootstrap_registers_rail_with_peers() -> None:
    bootstrap_plugins(
        [
            "water",
            "power",
            "gas",
            "communications",
            "road",
            "buildings",
            "renewables",
            "airport",
            "rail",
        ]
    )
    assert set(registry.kinds()) >= {
        "water",
        "power",
        "gas",
        "communications",
        "road",
        "buildings",
        "renewables",
        "airport",
        "rail",
    }
    plugin = registry.get("rail")
    assert isinstance(plugin, RailPlugin)
    keys = {row["key"] for row in plugin.metric_catalog()}
    assert keys == EXPECTED_RAIL_METRICS
    assert isinstance(registry.get("airport"), AirportPlugin)
    assert isinstance(registry.get("renewables"), RenewablesPlugin)


def test_bootstrap_unknown_kind_skipped_with_warning(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        bootstrap_plugins(["rail", "not_a_utility"])
    assert "rail" in registry.kinds()
    assert any(
        "not_a_utility" in rec.message and "skipped" in rec.message.lower()
        for rec in caplog.records
    )
