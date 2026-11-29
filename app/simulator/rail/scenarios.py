"""Rail simulator zone scenario modes — telemetry drivers only (no health/alerts).

Health evaluation is U4.4. This module only drives metric walks / discrete FSMs.
"""

from __future__ import annotations

from enum import StrEnum


class RailScenarioMode(StrEnum):
    """CLI / process-level scenario selection."""

    NORMAL = "normal"
    DEGRADING = "degrading"
    MIXED = "mixed"


class ZoneRailBehavior(StrEnum):
    """Per-zone telemetry behavior for the Rail simulator."""

    NORMAL = "normal"
    DEGRADING = "degrading"
    STRONG_DEGRADING = "strong_degrading"


# Demo-friendly four-zone mapping for MIXED mode (Airport/Renewables corridor parity).
# POC ASSUMPTION — corridor demo topology (DOMAIN_CONTRACT.md §5).
MIXED_ZONE_BEHAVIOR: dict[str, ZoneRailBehavior] = {
    "zone-a": ZoneRailBehavior.NORMAL,
    "zone-b": ZoneRailBehavior.NORMAL,
    "zone-c": ZoneRailBehavior.DEGRADING,
    "zone-d": ZoneRailBehavior.STRONG_DEGRADING,
}


def resolve_zone_behavior(
    mode: RailScenarioMode, zone_id: str | None
) -> ZoneRailBehavior:
    """Map process mode + zone id to per-zone telemetry behavior."""
    if mode == RailScenarioMode.NORMAL:
        return ZoneRailBehavior.NORMAL
    if mode == RailScenarioMode.DEGRADING:
        return ZoneRailBehavior.DEGRADING
    if zone_id and zone_id in MIXED_ZONE_BEHAVIOR:
        return MIXED_ZONE_BEHAVIOR[zone_id]
    return ZoneRailBehavior.NORMAL


def degradation_increment(behavior: ZoneRailBehavior) -> float:
    """
    Per-tick intensity step for degrading zones.

    Accumulated intensity (0→1) drives gradual metric drift and sticky discrete
    fault entry — not a health status flag (health is U4.4).
    """
    if behavior == ZoneRailBehavior.DEGRADING:
        return 0.035
    if behavior == ZoneRailBehavior.STRONG_DEGRADING:
        return 0.065
    return 0.0
