"""Utility registry — discover and resolve plugins by kind."""

from __future__ import annotations

from app.core.errors import PluginError
from app.core.logging import get_logger
from app.utilities.base import UtilityPlugin

logger = get_logger(__name__)


class UtilityRegistry:
    """In-process registry of enabled utility plugins."""

    def __init__(self) -> None:
        self._plugins: dict[str, UtilityPlugin] = {}

    def register(self, plugin: UtilityPlugin) -> None:
        kind = plugin.kind.lower()
        if kind in self._plugins:
            raise PluginError(f"Utility plugin already registered: {kind}")
        self._plugins[kind] = plugin
        logger.info("Registered utility plugin: %s (%s)", kind, plugin.display_name)

    def get(self, kind: str) -> UtilityPlugin:
        plugin = self._plugins.get(kind.lower())
        if plugin is None:
            raise PluginError(f"Unknown or disabled utility plugin: {kind}")
        return plugin

    def list(self) -> list[UtilityPlugin]:
        return list(self._plugins.values())

    def kinds(self) -> list[str]:
        return sorted(self._plugins.keys())


# Process-wide registry instance populated at application startup.
registry = UtilityRegistry()


def bootstrap_plugins(enabled_kinds: list[str]) -> UtilityRegistry:
    """
    Register plugins listed in configuration.

    Water, Power, Gas, Communications, Road, Buildings, Renewables, Airport, and Rail
    are implemented. Unknown kinds still warn/skip. Enable kinds via
    ``ENABLED_UTILITIES`` / ``enabled_utility_kinds`` (config-gated; Rail is not
    force-enabled in defaults).
    """
    from app.utilities.airport.plugin import AirportPlugin
    from app.utilities.buildings.plugin import BuildingsPlugin
    from app.utilities.communications.plugin import CommunicationsPlugin
    from app.utilities.gas.plugin import GasPlugin
    from app.utilities.power.plugin import PowerPlugin
    from app.utilities.rail.plugin import RailPlugin
    from app.utilities.renewables.plugin import RenewablesPlugin
    from app.utilities.road.plugin import RoadPlugin
    from app.utilities.water.plugin import WaterPlugin

    available: dict[str, type[UtilityPlugin]] = {
        "water": WaterPlugin,
        "power": PowerPlugin,
        "gas": GasPlugin,
        "communications": CommunicationsPlugin,
        "road": RoadPlugin,
        "buildings": BuildingsPlugin,
        "renewables": RenewablesPlugin,
        "airport": AirportPlugin,
        "rail": RailPlugin,
    }

    for kind in enabled_kinds:
        key = kind.lower()
        plugin_cls = available.get(key)
        if plugin_cls is None:
            logger.warning("No plugin implementation for utility kind '%s' — skipped", key)
            continue
        if key not in registry.kinds():
            registry.register(plugin_cls())

    return registry
