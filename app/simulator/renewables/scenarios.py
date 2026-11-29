"""Renewables simulator zone scenario modes — telemetry drivers only (no health/alerts).

Health evaluation is U2.4. This module only drives metric walks / discrete FSMs.
"""

from __future__ import annotations

from enum import StrEnum


class RenewablesScenarioMode(StrEnum):
    """CLI / process-level scenario selection."""

    NORMAL = "normal"
    DEGRADING = "degrading"
    MIXED = "mixed"


class ZoneRenewablesBehavior(StrEnum):
    """Per-zone telemetry behavior for the Renewables simulator."""

    NORMAL = "normal"
    DEGRADING = "degrading"
    STRONG_DEGRADING = "strong_degrading"


# Demo-friendly four-zone mapping for MIXED mode (Buildings/Gas corridor parity).
# POC ASSUMPTION — corridor demo topology (DOMAIN_CONTRACT.md §5).
MIXED_ZONE_BEHAVIOR: dict[str, ZoneRenewablesBehavior] = {
    "zone-a": ZoneRenewablesBehavior.NORMAL,
    "zone-b": ZoneRenewablesBehavior.NORMAL,
    "zone-c": ZoneRenewablesBehavior.DEGRADING,
    "zone-d": ZoneRenewablesBehavior.STRONG_DEGRADING,
}


def resolve_zone_behavior(
    mode: RenewablesScenarioMode, zone_id: str | None
) -> ZoneRenewablesBehavior:
    """Map process mode + zone id to per-zone telemetry behavior."""
    if mode == RenewablesScenarioMode.NORMAL:
        return ZoneRenewablesBehavior.NORMAL
    if mode == RenewablesScenarioMode.DEGRADING:
        return ZoneRenewablesBehavior.DEGRADING
    if zone_id and zone_id in MIXED_ZONE_BEHAVIOR:
        return MIXED_ZONE_BEHAVIOR[zone_id]
    return ZoneRenewablesBehavior.NORMAL


def degradation_increment(behavior: ZoneRenewablesBehavior) -> float:
    """
    Per-tick intensity step for degrading zones.

    Accumulated intensity (0→1) drives gradual metric drift and sticky inverter
    fault entry — not a health status flag (health is U2.4).
    """
    if behavior == ZoneRenewablesBehavior.DEGRADING:
        return 0.035
    if behavior == ZoneRenewablesBehavior.STRONG_DEGRADING:
        return 0.065
    return 0.0
