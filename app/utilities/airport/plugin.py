"""Airport utility plugin — U3.1 registration foundation."""

from __future__ import annotations

from typing import Any

from app.domain.enums import UtilityKind
from app.utilities.airport import metrics as airport_metrics
from app.utilities.base import UtilityPlugin


class AirportPlugin(UtilityPlugin):
    """Concrete Airport utility plugin (coexists with Water…Renewables)."""

    @property
    def kind(self) -> str:
        return UtilityKind.AIRPORT.value

    @property
    def display_name(self) -> str:
        return "Airport"

    def metric_catalog(self) -> list[dict[str, Any]]:
        return airport_metrics.catalog()

    def asset_types(self) -> list[str]:
        return list(airport_metrics.ASSET_TYPE_METRICS.keys())

    def validate_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        # Foundation: pass-through. Stricter validation lands with health phases.
        return dict(profile)

    def process_telemetry(self, envelope: dict[str, Any]) -> None:
        # Condition assessment is owned by a future AirportService (peer parity),
        # invoked from TelemetryService / the Airport simulator — not here.
        return None
