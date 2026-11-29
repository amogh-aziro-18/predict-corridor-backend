"""Road simulator zone scenario modes — telemetry trend drivers only (no health/alerts)."""

from __future__ import annotations

from enum import StrEnum


class RoadScenarioMode(StrEnum):
    """CLI / process-level scenario selection."""

    NORMAL = "normal"
    DEGRADING = "degrading"
    MIXED = "mixed"


class ZoneRoadBehavior(StrEnum):
    """Per-zone telemetry behavior for the Road simulator."""

    NORMAL = "normal"
    DEGRADING = "degrading"
    STRONG_DEGRADING = "strong_degrading"


# Demo-friendly four-zone mapping for MIXED mode (Communications/Gas corridor parity).
# POC ASSUMPTION — four zones are corridor demo topology, not a verified road network.
MIXED_ZONE_BEHAVIOR: dict[str, ZoneRoadBehavior] = {
    "zone-a": ZoneRoadBehavior.NORMAL,
    "zone-b": ZoneRoadBehavior.NORMAL,
    "zone-c": ZoneRoadBehavior.DEGRADING,
    "zone-d": ZoneRoadBehavior.STRONG_DEGRADING,
}


def resolve_zone_behavior(mode: RoadScenarioMode, zone_id: str | None) -> ZoneRoadBehavior:
    """Map process mode + zone id to per-zone telemetry behavior."""
    if mode == RoadScenarioMode.NORMAL:
        return ZoneRoadBehavior.NORMAL
    if mode == RoadScenarioMode.DEGRADING:
        return ZoneRoadBehavior.DEGRADING
    if zone_id and zone_id in MIXED_ZONE_BEHAVIOR:
        return MIXED_ZONE_BEHAVIOR[zone_id]
    return ZoneRoadBehavior.NORMAL


def degradation_increment(behavior: ZoneRoadBehavior) -> float:
    """
    Per-tick intensity step for degrading zones.

    Accumulated intensity (0→1) drives gradual traffic pressure and sticky
    incident entry — not a health status flag (health is Phase R3).
    """
    if behavior == ZoneRoadBehavior.DEGRADING:
        return 0.035
    if behavior == ZoneRoadBehavior.STRONG_DEGRADING:
        return 0.065
    return 0.0
