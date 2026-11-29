"""Phase F / F+ — moment-in-time corridor report schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class CorridorReportUtilityOut(BaseModel):
    utility: str
    available: bool = True
    posture: str
    overall_health: float | None = None
    overall_condition: str | None = None
    asset_count: int = 0
    critical_assets: int = 0
    active_alerts: int = 0
    api_status: str = "unknown"
    """Honest availability note — never invent a healthy % when missing."""
    status_note: str | None = None


class CorridorReportTotalsOut(BaseModel):
    total_assets: int = 0
    critical_assets: int = 0
    active_alerts: int = 0


class CorridorReportRecommendationOut(BaseModel):
    id: str
    title: str
    priority: str
    source: str | None = None
    rule_code: str | None = None
    affected_asset: str = ""
    affected_zone: str = ""
    """Plain-language recommended action when available from OI (not a JSON dump)."""
    action: str | None = None


class CorridorReportDependencyExposureOut(BaseModel):
    available: bool = False
    hypothetical: bool = True
    contributes_to_overall_posture: bool = False
    source_asset_ids: list[str] = Field(default_factory=list)
    affected_asset_ids: list[str] = Field(default_factory=list)
    affected_utilities: list[str] = Field(default_factory=list)
    affected_zones: list[str] = Field(default_factory=list)
    source_count: int = 0
    note: str = (
        "Illustrative POC dependency exposure — not verified facility topology; "
        "does not elevate corridor operational posture."
    )


class CorridorReportMetaOut(BaseModel):
    live_utility_count: int = 9
    port_included: bool = False
    snapshot_kind: str = "moment_in_time"
    excel_csv_status: str = "later_intent_only"
    report_id: str | None = None


class PdmRiskRowOut(BaseModel):
    asset_id: str
    asset_name: str = ""
    risk_level: str | None = None
    risk_probability: float | None = None
    prediction: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    affected_zone: str | None = None


class PdmUtilityOutlookOut(BaseModel):
    utility: str
    model: str | None = None
    model_version: str | None = None
    artifact_exists: bool = False
    inference: str = "train_required"
    reason: str | None = None
    top_risks: list[PdmRiskRowOut] = Field(default_factory=list)
    risk_count: int = 0


class ForecastStatusSliceOut(BaseModel):
    utility: str
    model: str | None = None
    inference: str = "train_required"
    artifact_exists: bool = False
    honesty: str = (
        "Forecast status only — Persistence/Prophet readiness; not failure curves."
    )
    detail: str | None = None


class ReportSnapshotOut(BaseModel):
    """Unified moment-in-time report payload for the four live templates."""

    report_id: str
    title: str
    generated_at: datetime
    assessment_kind: str
    disclaimer: str
    cadence_label: str
    cadence_note: str = (
        "Suggested cadence · content is live at generation time "
        "(not a stored weekly/monthly rollup)."
    )
    overall_posture: str | None = None
    explanation: str = ""
    situation_summary: str = ""
    """2–4 sentence plant-manager summary derived from live snapshot fields only."""
    executive_summary: str = ""
    utilities: list[CorridorReportUtilityOut] = Field(default_factory=list)
    totals: CorridorReportTotalsOut | None = None
    recommendations: list[CorridorReportRecommendationOut] = Field(default_factory=list)
    source_counts: dict[str, int] = Field(default_factory=dict)
    dependency_exposure: CorridorReportDependencyExposureOut | None = None
    pdm_utilities: list[PdmUtilityOutlookOut] = Field(default_factory=list)
    forecast_status: list[ForecastStatusSliceOut] = Field(default_factory=list)
    meta: CorridorReportMetaOut = Field(default_factory=CorridorReportMetaOut)
    extras: dict[str, Any] = Field(default_factory=dict)


# Back-compat alias used by Phase F corridor-snapshot shape consumers.
class CorridorReportSnapshotOut(BaseModel):
    """Legacy corridor-ops JSON shape (Phase F). Prefer ReportSnapshotOut."""

    generated_at: datetime
    assessment_kind: str = "moment_in_time_corridor_snapshot"
    disclaimer: str
    overall_posture: str
    explanation: str = ""
    situation_summary: str = ""
    utilities: list[CorridorReportUtilityOut] = Field(default_factory=list)
    totals: CorridorReportTotalsOut = Field(default_factory=CorridorReportTotalsOut)
    top_recommendations: list[CorridorReportRecommendationOut] = Field(default_factory=list)
    dependency_exposure: CorridorReportDependencyExposureOut | None = None
    meta: CorridorReportMetaOut = Field(default_factory=CorridorReportMetaOut)


class AvailableReportOut(BaseModel):
    id: str
    title: str
    description: str
    cadence_label: str
    cadence_note: str = (
        "Suggested cadence · content is live at generation time "
        "(not a stored weekly/monthly rollup)."
    )
    category: str = "Operations"
    formats: list[str] = Field(default_factory=lambda: ["JSON", "PDF"])
    snapshot_path: str
    pdf_path: str
    excel_csv_status: str = "not_live"
