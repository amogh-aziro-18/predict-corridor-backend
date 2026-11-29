"""
Phase G — read-only platform posture composition.

Assembles facts from health, live utility kinds, ML POC constants, report catalog,
and simulator CLI strings. Does not expose writable config or invent schedules.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as pkg_version

from fastapi import Request

from app.api.schemas.settings import (
    DomainStatusOut,
    PlatformSettingsOut,
    PredictiveFactsOut,
    ReportsFactsOut,
    SimulationFactsOut,
    WorkOrdersPolicyOut,
)
from app.core.config import get_settings
from app.ml.rail.constants import DEFAULT_FORECAST_HORIZON, DEFAULT_FORECAST_INTERVAL
from app.services.corridor_report_service import LIVE_REPORT_UTILITIES, REPORT_CATALOG

DISCLAIMER = (
    "Read-only platform posture from live health and product constants. "
    "Not a writable configuration API, operator provisioning console, or "
    "threshold editor. Rules = health; ML = decision support; GET never trains; "
    "work orders are human-initiated only. Port is out of scope."
)

ZONES = ("zone-a", "zone-b", "zone-c", "zone-d")


class PlatformSettingsService:
    def build(self, request: Request | None = None) -> PlatformSettingsOut:
        cfg = get_settings()
        mqtt_connected = False
        if request is not None:
            mqtt_client = getattr(request.app.state, "mqtt_client", None)
            mqtt_connected = bool(
                mqtt_client and getattr(mqtt_client, "connected", False)
            )

        # Product live set (Water–Rail) — Port never included.
        live = list(LIVE_REPORT_UTILITIES)

        horizon_hours = DEFAULT_FORECAST_HORIZON.total_seconds() / 3600.0
        template_ids = [row["id"] for row in REPORT_CATALOG]

        return PlatformSettingsOut(
            assessment_kind="read_only_platform_posture",
            writable=False,
            disclaimer=DISCLAIMER,
            app_name=cfg.app_name,
            app_env=cfg.app_env,
            api_status="ok",
            version=_package_version(),
            live_utilities=live,
            live_utility_count=len(live),
            port_included=False,
            zones=list(ZONES),
            work_orders_policy=WorkOrdersPolicyOut(),
            predictive=PredictiveFactsOut(
                forecast_horizon_poc=(
                    f"≈{horizon_hours:g}h @ {DEFAULT_FORECAST_INTERVAL} "
                    "(Prophet/Persistence where applicable — POC, not a 14-day BI horizon)"
                ),
                forecast_horizon_hours=horizon_hours,
                forecast_interval=str(DEFAULT_FORECAST_INTERVAL),
                get_never_trains=True,
                rules_are_health=True,
                ml_is_decision_support=True,
            ),
            simulation=SimulationFactsOut(
                master_cli=(
                    "python -m app.simulator.corridor --mode mixed --interval 10"
                ),
                single_example_cli="python -m app.simulator.rail --mode mixed --ticks 10",
                default_mode="mixed",
                zone_map="A/B normal · C/D stress (mixed)",
                summary=(
                    "Run single-utility simulators or the master corridor orchestrator. "
                    "Under load prefer --interval 10-15 (not 5) so dashboards/reports stay responsive. "
                    "No invented runs/day or concurrent slot quotas."
                ),
            ),
            reports=ReportsFactsOut(
                snapshot_kind="moment_in_time",
                template_ids=template_ids,
                path="/reports",
            ),
            mqtt_enabled=bool(cfg.mqtt_enabled),
            mqtt_connected=mqtt_connected,
            corridor_display_name="Industrial Corridor 01",
            operating_authority_display="NICDC Corridor Operations Authority",
            identity_persisted=False,
            data_domains=_data_domains(),
        )


def _package_version() -> str | None:
    try:
        return pkg_version("predict-corridor-backend")
    except PackageNotFoundError:
        return "0.1.0-demo"


def _data_domains() -> list[DomainStatusOut]:
    return [
        DomainStatusOut(name="Mission Control", path="/", status="live"),
        DomainStatusOut(name="Corridor & zones", path="/corridor · /zones", status="live"),
        DomainStatusOut(
            name="Utilities & assets (Water–Rail)",
            path="/utilities · /assets",
            status="live",
        ),
        DomainStatusOut(
            name="Port utility",
            path="catalog only",
            status="out_of_scope",
        ),
        DomainStatusOut(
            name="Predictions & AI recommendations",
            path="/ai · /predictions",
            status="live",
        ),
        DomainStatusOut(
            name="Operations & technicians",
            path="/operations · /technicians",
            status="live",
        ),
        DomainStatusOut(name="GIS", path="/gis", status="live"),
        DomainStatusOut(
            name="Weather & environment",
            path="/weather · /environment",
            status="live",
        ),
        DomainStatusOut(
            name="Digital twin & simulation",
            path="/digital-twin",
            status="live",
        ),
        DomainStatusOut(
            name="Reports (moment-in-time)",
            path="/reports",
            status="live",
        ),
        DomainStatusOut(
            name="Compliance",
            path="/compliance",
            status="pointer",
        ),
    ]
