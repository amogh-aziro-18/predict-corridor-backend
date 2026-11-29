"""
Corridor resilience diagnostic schemas (Phase 14.14).

Operator-facing categorical postures only — not a numeric resilience score.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class DiagnosticSliceOut(BaseModel):
    """One diagnostic facet (utility / environment / weather / operations)."""

    id: str
    label: str
    posture: str = Field(description="HEALTHY | STABLE | AT RISK | CRITICAL | UNAVAILABLE")
    kind: str = Field(
        description="operational | environmental | predictive | weather | operations",
    )
    summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    evidence: list[str] = Field(default_factory=list)


class ZoneResilienceDiagnosticOut(BaseModel):
    """
    Stage 8.4 — per-zone operational posture from existing utility zone summaries.

    Categorical only — does not use Zone.health as a live score.
    Weather/environment fields are zone-anchor context, not asset telemetry.
    """

    zone_id: str
    zone_name: str | None = None
    operational_posture: str = Field(
        description="HEALTHY | STABLE | AT RISK | CRITICAL | UNAVAILABLE",
    )
    utility_postures: dict[str, str] = Field(
        default_factory=dict,
        description="Operator postures for water/power/gas/communications/road",
    )
    unavailable_utilities: list[str] = Field(default_factory=list)
    dependency_zones_hint: list[str] = Field(
        default_factory=list,
        description="Related zones from dependency exposure evidence only (empty when none)",
    )
    weather_context_posture: str | None = None
    environmental_context_posture: str | None = None
    context_note: str | None = Field(
        default=(
            "Weather/environment for this zone use Delhi zone-anchor coordinates — "
            "not per-asset sensors. Forecast signals are not observed events."
        ),
    )


class ResilienceDiagnosticOut(BaseModel):
    """
    Corridor-level operational diagnostic for the Resilience page.

    Composes existing dashboard, resilience assessment, alerts, work orders,
    and asset registry fields. Does not invent a 0–100 resilience score.
    """

    overall_posture: str = Field(
        description=(
            "HEALTHY | STABLE | AT RISK | CRITICAL | UNAVAILABLE — "
            "worst of operational posture and weather/environment context"
        ),
    )
    why: str
    why_bullets: list[str] = Field(default_factory=list)
    slices: list[DiagnosticSliceOut] = Field(default_factory=list)
    environmental_context_posture: str | None = None
    weather_context_posture: str | None = None
    operational_posture: str | None = None
    predictive_notes: list[str] = Field(default_factory=list)
    # Stage 8.1 — availability transparency (optional; existing clients ignore).
    utilities_available: int | None = None
    utilities_unavailable: int | None = None
    # Stage 8.4 — zone operational comparison (optional; corridor fields unchanged).
    zones: list[ZoneResilienceDiagnosticOut] = Field(default_factory=list)
    assessed_at: datetime
    note: str
