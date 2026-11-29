"""Buildings simulator zone scenario modes — telemetry drivers only (no health/alerts).

Health evaluation is U1.4. This module only drives metric walks / discrete FSMs.
"""

from __future__ import annotations

from enum import StrEnum


class BuildingsScenarioMode(StrEnum):
    """CLI / process-level scenario selection."""

    NORMAL = "normal"
    DEGRADING = "degrading"
    MIXED = "mixed"


class ZoneBuildingsBehavior(StrEnum):
    """Per-zone telemetry behavior for the Buildings simulator."""

    NORMAL = "normal"
    DEGRADING = "degrading"
    STRONG_DEGRADING = "strong_degrading"


# Demo-friendly four-zone mapping for MIXED mode (Gas/Comm/Road corridor parity).
# POC ASSUMPTION — corridor demo topology (DOMAIN_CONTRACT.md §5 U1.0.1).
MIXED_ZONE_BEHAVIOR: dict[str, ZoneBuildingsBehavior] = {
    "zone-a": ZoneBuildingsBehavior.NORMAL,
    "zone-b": ZoneBuildingsBehavior.NORMAL,
    "zone-c": ZoneBuildingsBehavior.DEGRADING,
    "zone-d": ZoneBuildingsBehavior.STRONG_DEGRADING,
}


def resolve_zone_behavior(
    mode: BuildingsScenarioMode, zone_id: str | None
) -> ZoneBuildingsBehavior:
    """Map process mode + zone id to per-zone telemetry behavior."""
    if mode == BuildingsScenarioMode.NORMAL:
        return ZoneBuildingsBehavior.NORMAL
    if mode == BuildingsScenarioMode.DEGRADING:
        return ZoneBuildingsBehavior.DEGRADING
    if zone_id and zone_id in MIXED_ZONE_BEHAVIOR:
        return MIXED_ZONE_BEHAVIOR[zone_id]
    return ZoneBuildingsBehavior.NORMAL


def degradation_increment(behavior: ZoneBuildingsBehavior) -> float:
    """
    Per-tick intensity step for degrading zones.

    Accumulated intensity (0→1) drives gradual metric drift and sticky fault
    entry — not a health status flag (health is U1.4).
    """
    if behavior == ZoneBuildingsBehavior.DEGRADING:
        return 0.035
    if behavior == ZoneBuildingsBehavior.STRONG_DEGRADING:
        return 0.065
    return 0.0
