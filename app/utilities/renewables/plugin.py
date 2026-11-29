"""Renewables utility plugin — U2.1 registration foundation."""

from __future__ import annotations

from typing import Any

from app.domain.enums import UtilityKind
from app.utilities.base import UtilityPlugin
from app.utilities.renewables import metrics as renewables_metrics


class RenewablesPlugin(UtilityPlugin):
    """Concrete Renewables utility plugin (coexists with Water…Buildings)."""

    @property
    def kind(self) -> str:
        return UtilityKind.RENEWABLES.value

    @property
    def display_name(self) -> str:
        return "Renewables"

    def metric_catalog(self) -> list[dict[str, Any]]:
        return renewables_metrics.catalog()

    def asset_types(self) -> list[str]:
        return list(renewables_metrics.ASSET_TYPE_METRICS.keys())

    def validate_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        # Foundation: pass-through. Stricter validation lands with health phases.
        return dict(profile)

    def process_telemetry(self, envelope: dict[str, Any]) -> None:
        # Condition assessment is owned by a future RenewablesService (peer parity),
        # invoked from TelemetryService / the Renewables simulator — not here.
        return None
