"""Road utility plugin — Phase R1 registration foundation."""

from __future__ import annotations

from typing import Any

from app.domain.enums import UtilityKind
from app.utilities.base import UtilityPlugin
from app.utilities.road import metrics as road_metrics


class RoadPlugin(UtilityPlugin):
    """Concrete Road utility plugin (coexists with Water, Power, Gas, Communications)."""

    @property
    def kind(self) -> str:
        return UtilityKind.ROAD.value

    @property
    def display_name(self) -> str:
        return "Road"

    def metric_catalog(self) -> list[dict[str, Any]]:
        return road_metrics.catalog()

    def asset_types(self) -> list[str]:
        return list(road_metrics.ASSET_TYPE_METRICS.keys())

    def validate_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        # R1 foundation: pass-through. Stricter validation lands with health/seed phases.
        return dict(profile)

    def process_telemetry(self, envelope: dict[str, Any]) -> None:
        # Condition assessment will be owned by RoadService in a later phase
        # (Communications / Gas / Power parity) — not the plugin hook.
        return None
