"""Rail utility plugin — U4.1 registration foundation."""

from __future__ import annotations

from typing import Any

from app.domain.enums import UtilityKind
from app.utilities.base import UtilityPlugin
from app.utilities.rail import metrics as rail_metrics


class RailPlugin(UtilityPlugin):
    """Concrete Rail utility plugin (coexists with Water…Airport)."""

    @property
    def kind(self) -> str:
        return UtilityKind.RAIL.value

    @property
    def display_name(self) -> str:
        return "Rail"

    def metric_catalog(self) -> list[dict[str, Any]]:
        return rail_metrics.catalog()

    def asset_types(self) -> list[str]:
        return list(rail_metrics.ASSET_TYPE_METRICS.keys())

    def validate_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        # Foundation: pass-through. Stricter validation lands with health phases.
        return dict(profile)

    def process_telemetry(self, envelope: dict[str, Any]) -> None:
        # Condition assessment is owned by a future RailService (peer parity),
        # invoked from TelemetryService / the Rail simulator — not here.
        return None
