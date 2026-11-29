"""Phase H — operational compliance posture (not certified audit)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class ComplianceLensOut(BaseModel):
    id: str
    title: str
    status: str = Field(description="stable | watch | attention_needed")
    summary: str
    evidence_refs: dict[str, int | str | float | bool | None] = Field(default_factory=dict)


class ComplianceTotalsOut(BaseModel):
    open_alerts: int = 0
    critical_alerts: int = 0
    high_alerts: int = 0
    critical_assets: int = 0
    live_utility_count: int = 9
    port_included: bool = False


class CompliancePostureOut(BaseModel):
    """Thin operational posture from live corridor signals — never a certificate."""

    generated_at: datetime
    assessment_kind: str = "operational_posture_not_certified"
    disclaimer: str
    corridor_status: str = Field(description="stable | watch | attention_needed")
    overall_posture: str
    lenses: list[ComplianceLensOut] = Field(default_factory=list)
    totals: ComplianceTotalsOut = Field(default_factory=ComplianceTotalsOut)
    certified: bool = False
