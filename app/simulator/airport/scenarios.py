"""Airport simulator zone scenario modes — telemetry drivers only (no health/alerts).

Health evaluation is U3.4. This module only drives metric walks / discrete FSMs.
"""

from __future__ import annotations

from enum import StrEnum


class AirportScenarioMode(StrEnum):
    """CLI / process-level scenario selection."""

    NORMAL = "normal"
    DEGRADING = "degrading"
    MIXED = "mixed"


class ZoneAirportBehavior(StrEnum):
    """Per-zone telemetry behavior for the Airport simulator."""

    NORMAL = "normal"
    DEGRADING = "degrading"
    STRONG_DEGRADING = "strong_degrading"


# Demo-friendly four-zone mapping for MIXED mode (Renewables/Buildings corridor parity).
# POC ASSUMPTION — corridor demo topology (DOMAIN_CONTRACT.md §5).
MIXED_ZONE_BEHAVIOR: dict[str, ZoneAirportBehavior] = {
    "zone-a": ZoneAirportBehavior.NORMAL,
    "zone-b": ZoneAirportBehavior.NORMAL,
    "zone-c": ZoneAirportBehavior.DEGRADING,
    "zone-d": ZoneAirportBehavior.STRONG_DEGRADING,
}


def resolve_zone_behavior(
    mode: AirportScenarioMode, zone_id: str | None
) -> ZoneAirportBehavior:
    """Map process mode + zone id to per-zone telemetry behavior."""
    if mode == AirportScenarioMode.NORMAL:
        return ZoneAirportBehavior.NORMAL
    if mode == AirportScenarioMode.DEGRADING:
        return ZoneAirportBehavior.DEGRADING
    if zone_id and zone_id in MIXED_ZONE_BEHAVIOR:
        return MIXED_ZONE_BEHAVIOR[zone_id]
    return ZoneAirportBehavior.NORMAL


def degradation_increment(behavior: ZoneAirportBehavior) -> float:
    """
    Per-tick intensity step for degrading zones.

    Accumulated intensity (0→1) drives gradual metric drift and sticky discrete
    fault entry — not a health status flag (health is U3.4).
    """
    if behavior == ZoneAirportBehavior.DEGRADING:
        return 0.035
    if behavior == ZoneAirportBehavior.STRONG_DEGRADING:
        return 0.065
    return 0.0
