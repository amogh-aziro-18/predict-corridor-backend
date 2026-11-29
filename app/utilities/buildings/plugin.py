"""Buildings utility plugin — U1.1 registration foundation."""

from __future__ import annotations

from typing import Any

from app.domain.enums import UtilityKind
from app.utilities.base import UtilityPlugin
from app.utilities.buildings import metrics as buildings_metrics


class BuildingsPlugin(UtilityPlugin):
    """Concrete Buildings utility plugin (coexists with Water…Road)."""

    @property
    def kind(self) -> str:
        return UtilityKind.BUILDINGS.value

    @property
    def display_name(self) -> str:
        return "Buildings"

    def metric_catalog(self) -> list[dict[str, Any]]:
        return buildings_metrics.catalog()

    def asset_types(self) -> list[str]:
        return list(buildings_metrics.ASSET_TYPE_METRICS.keys())

    def validate_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        # Foundation: pass-through. Stricter validation lands with health phases.
        return dict(profile)

    def process_telemetry(self, envelope: dict[str, Any]) -> None:
        # Condition assessment is owned by BuildingsService (peer parity),
        # invoked from TelemetryService / the Buildings simulator — not here.
        return None
