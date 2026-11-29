"""Phase G — read-only platform settings / posture schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class WorkOrdersPolicyOut(BaseModel):
    human_initiated_only: bool = True
    auto_create_from_alerts: bool = False
    auto_create_from_oi: bool = False
    auto_create_from_ml: bool = False
    summary: str = (
        "Work orders are human-initiated only — no auto-create from alerts, OI, or ML."
    )


class PredictiveFactsOut(BaseModel):
    forecast_horizon_poc: str = "≈1h @ 1min (Prophet/Persistence where applicable)"
    forecast_horizon_hours: float = 1.0
    forecast_interval: str = "1min"
    get_never_trains: bool = True
    rules_are_health: bool = True
    ml_is_decision_support: bool = True
    summary: str = (
        "Rules = operational health. ML (Prophet/XGBoost) = decision support. "
        "GET endpoints never train — Train is an explicit operator action."
    )


class SimulationFactsOut(BaseModel):
    master_cli: str = "python -m app.simulator.corridor --mode mixed --interval 5"
    single_example_cli: str = "python -m app.simulator.rail --mode mixed --ticks 10"
    default_mode: str = "mixed"
    zone_map: str = "A/B normal · C/D stress (mixed)"
    summary: str = (
        "Run single-utility simulators or the master corridor orchestrator. "
        "No invented runs/day or concurrent slot quotas."
    )


class ReportsFactsOut(BaseModel):
    snapshot_kind: str = "moment_in_time"
    template_ids: list[str] = Field(default_factory=list)
    cadence_note: str = (
        "Suggested cadence labels on /reports are not stored weekly/monthly BI rollups."
    )
    path: str = "/reports"


class DomainStatusOut(BaseModel):
    name: str
    path: str
    status: str  # live | out_of_scope | pointer


class PlatformSettingsOut(BaseModel):
    """Read-only platform posture — not a writable config control plane."""

    assessment_kind: str = "read_only_platform_posture"
    writable: bool = False
    disclaimer: str
    app_name: str
    app_env: str
    api_status: str = "ok"
    version: str | None = None
    live_utilities: list[str] = Field(default_factory=list)
    live_utility_count: int = 9
    port_included: bool = False
    zones: list[str] = Field(default_factory=list)
    work_orders_policy: WorkOrdersPolicyOut = Field(default_factory=WorkOrdersPolicyOut)
    predictive: PredictiveFactsOut = Field(default_factory=PredictiveFactsOut)
    simulation: SimulationFactsOut = Field(default_factory=SimulationFactsOut)
    reports: ReportsFactsOut = Field(default_factory=ReportsFactsOut)
    mqtt_enabled: bool = False
    mqtt_connected: bool = False
    corridor_display_name: str = "Industrial Corridor 01"
    operating_authority_display: str = "NICDC Corridor Operations Authority"
    identity_persisted: bool = False
    data_domains: list[DomainStatusOut] = Field(default_factory=list)
