"""
Phase H — thin operational compliance posture from live corridor signals.

Evidence for operators — not ISO/CPCB certificates, not audit scores, not
predicted audit %. Weather/env are context only; ML does not become a score.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.api.schemas.compliance import (
    ComplianceLensOut,
    CompliancePostureOut,
    ComplianceTotalsOut,
)
from app.domain.enums import AlertStatus
from app.services.alert_service import AlertService
from app.services.corridor_report_service import LIVE_REPORT_UTILITIES
from app.services.dashboard_service import DashboardService

DISCLAIMER = (
    "Operational posture derived from live corridor signals (utility posture, "
    "open alerts, optional weather/environment context, categorical resilience). "
    "Not a certified audit, not ISO 14001/45001/50001 scores, not CPCB attestation, "
    "not a regulator evidence pack. Weather/ML do not rewrite utility health. "
    "Work orders remain human-initiated."
)

_POSTURE_RANK = {
    "HEALTHY": 0,
    "STABLE": 1,
    "DEGRADED": 2,
    "AT RISK": 2,
    "CRITICAL": 3,
    "UNAVAILABLE": 3,
}


class CompliancePostureService:
    def __init__(self, db: Session) -> None:
        self._db = db

    def build_posture(self) -> CompliancePostureOut:
        # Skip dep exposure walk — compliance lenses use alerts + util postures.
        corridor = DashboardService(self._db).corridor_dashboard(
            include_dependency_exposure=False,
        )
        alerts = self._active_alerts()

        critical_alerts = sum(1 for a in alerts if str(a.severity).lower() == "critical")
        high_alerts = sum(1 for a in alerts if str(a.severity).lower() == "high")
        open_alerts = len(alerts)

        util_rows = [
            u
            for u in (corridor.utilities or [])
            if str(u.utility).lower() in LIVE_REPORT_UTILITIES
        ]
        worst_util = "HEALTHY"
        for u in util_rows:
            p = str(u.posture or "").upper()
            if _POSTURE_RANK.get(p, 0) > _POSTURE_RANK.get(worst_util, 0):
                worst_util = p

        overall = str(corridor.overall_posture or worst_util).upper()
        corridor_status = self._derive_status(
            overall_posture=overall,
            critical_alerts=critical_alerts,
            high_alerts=high_alerts,
            degraded_utils=sum(
                1
                for u in util_rows
                if str(u.posture).upper() in {"DEGRADED", "CRITICAL", "UNAVAILABLE", "AT RISK"}
            ),
        )

        lenses = [
            self._lens_corridor(overall, corridor_status, corridor),
            self._lens_utilities(util_rows),
            self._lens_alerts(alerts, critical_alerts, high_alerts),
            self._lens_weather_env(),
            self._lens_resilience(overall),
        ]

        return CompliancePostureOut(
            generated_at=datetime.now(timezone.utc),
            assessment_kind="operational_posture_not_certified",
            disclaimer=DISCLAIMER,
            corridor_status=corridor_status,
            overall_posture=overall,
            lenses=lenses,
            totals=ComplianceTotalsOut(
                open_alerts=open_alerts,
                critical_alerts=critical_alerts,
                high_alerts=high_alerts,
                critical_assets=int(corridor.total_critical_assets or 0),
                live_utility_count=len(LIVE_REPORT_UTILITIES),
                port_included=False,
            ),
            certified=False,
        )

    def _active_alerts(self) -> list[Any]:
        try:
            svc = AlertService(self._db)
            open_rows = svc.list_alerts(status=AlertStatus.OPEN.value)
            ack_rows = svc.list_alerts(status=AlertStatus.ACKNOWLEDGED.value)
            return list(open_rows) + list(ack_rows)
        except Exception:
            return []

    @staticmethod
    def _derive_status(
        *,
        overall_posture: str,
        critical_alerts: int,
        high_alerts: int,
        degraded_utils: int,
    ) -> str:
        posture = overall_posture.upper()
        if critical_alerts > 0 or posture in {"CRITICAL", "UNAVAILABLE"}:
            return "attention_needed"
        if high_alerts > 0 or degraded_utils > 0 or posture in {"DEGRADED", "AT RISK"}:
            return "watch"
        if posture == "STABLE" and high_alerts == 0:
            return "watch" if degraded_utils else "stable"
        return "stable"

    def _lens_corridor(
        self, overall: str, status: str, corridor: Any
    ) -> ComplianceLensOut:
        return ComplianceLensOut(
            id="ops-corridor",
            title="Corridor operations posture",
            status=status,
            summary=(
                f"Overall corridor posture is {overall}. "
                "Categorical composition from live Water–Rail dashboards — "
                "not a certified compliance score."
            ),
            evidence_refs={
                "overall_posture": overall,
                "total_active_alerts": int(getattr(corridor, "total_active_alerts", 0) or 0),
                "total_critical_assets": int(
                    getattr(corridor, "total_critical_assets", 0) or 0
                ),
            },
        )

    def _lens_utilities(self, util_rows: list[Any]) -> ComplianceLensOut:
        by_posture = Counter(str(u.posture).upper() for u in util_rows)
        criticalish = by_posture.get("CRITICAL", 0) + by_posture.get("UNAVAILABLE", 0)
        degraded = by_posture.get("DEGRADED", 0) + by_posture.get("AT RISK", 0)
        if criticalish:
            status = "attention_needed"
        elif degraded:
            status = "watch"
        else:
            status = "stable"
        parts = [f"{k}:{v}" for k, v in sorted(by_posture.items())]
        return ComplianceLensOut(
            id="ops-utilities",
            title="Utility condition posture",
            status=status,
            summary=(
                f"{len(util_rows)} live utilities (Port out of scope). "
                f"Posture mix: {', '.join(parts) or 'none'}."
            ),
            evidence_refs={
                "live_utilities": len(util_rows),
                "critical_or_unavailable": criticalish,
                "degraded": degraded,
                "port_included": False,
            },
        )

    def _lens_alerts(
        self, alerts: list[Any], critical_alerts: int, high_alerts: int
    ) -> ComplianceLensOut:
        if critical_alerts:
            status = "attention_needed"
        elif high_alerts or len(alerts) > 0:
            status = "watch"
        else:
            status = "stable"
        by_util = Counter(str(a.utility_kind).lower() for a in alerts)
        return ComplianceLensOut(
            id="ops-alerts",
            title="Open alert pressure",
            status=status,
            summary=(
                f"{len(alerts)} open/acknowledged alerts "
                f"({critical_alerts} critical, {high_alerts} high). "
                "Alert pressure is operational evidence — not an audit finding register."
            ),
            evidence_refs={
                "open_alerts": len(alerts),
                "critical_alerts": critical_alerts,
                "high_alerts": high_alerts,
                **{f"utility_{k}": v for k, v in sorted(by_util.items()) if k != "port"},
            },
        )

    def _lens_weather_env(self) -> ComplianceLensOut:
        weather_signals = 0
        env_signals = 0
        weather_sev = "none"
        env_sev = "none"
        available = False
        weather_note = None
        env_note = None
        try:
            from app.services.weather_impact_service import WeatherImpactService

            # Short horizon — HTTP timeout is ~3s; fail soft on provider hang.
            w = WeatherImpactService(self._db).assess(hours=6)
            available = True
            weather_signals = len(getattr(w, "signals", None) or [])
            weather_sev = str(getattr(w, "overall_severity", "none") or "none")
        except Exception as exc:  # noqa: BLE001
            weather_note = f"weather_inputs_unavailable: {exc}"
        try:
            from app.services.environment_impact_service import EnvironmentImpactService

            e = EnvironmentImpactService(self._db).assess(hours=6)
            available = True
            env_signals = len(getattr(e, "signals", None) or [])
            env_sev = str(getattr(e, "overall_severity", "none") or "none")
        except Exception as exc:  # noqa: BLE001
            env_note = f"environment_inputs_unavailable: {exc}"

        hot = {"critical", "high"}
        if weather_sev.lower() in hot or env_sev.lower() in hot:
            status = "watch"
        elif weather_signals or env_signals:
            status = "watch"
        else:
            status = "stable"

        if available:
            summary = (
                "Weather and environment impact context only — does not rewrite utility health. "
                f"Weather severity={weather_sev} ({weather_signals} signals); "
                f"environment severity={env_sev} ({env_signals} signals)."
            )
        else:
            summary = (
                "Weather/environment impact inputs_unavailable at snapshot time "
                "(short timeout / cache miss) — corridor posture still returned."
            )
            if weather_note or env_note:
                summary = f"{summary} {[weather_note, env_note]}"

        return ComplianceLensOut(
            id="context-weather-env",
            title="Weather / environment context",
            status=status if available else "stable",
            summary=summary,
            evidence_refs={
                "impact_available": available,
                "weather_signals": weather_signals,
                "environment_signals": env_signals,
                "weather_severity": weather_sev,
                "environment_severity": env_sev,
                "rewrites_health": False,
                "inputs_unavailable": not available,
            },
        )

    def _lens_resilience(self, overall: str) -> ComplianceLensOut:
        # Cheap categorical mirror of corridor posture — full diagnostic lives on /resilience.
        resilience_posture = overall
        rank = _POSTURE_RANK.get(resilience_posture, 0)
        if rank >= 3:
            status = "attention_needed"
        elif rank >= 2:
            status = "watch"
        else:
            status = "stable"

        return ComplianceLensOut(
            id="ops-resilience",
            title="Resilience diagnostic",
            status=status,
            summary=(
                f"Categorical resilience pointer {resilience_posture} from live corridor "
                "composition. Open /resilience for the full diagnostic. Not a 0–100 score "
                "or compliance certificate."
            ),
            evidence_refs={
                "resilience_posture": resilience_posture,
                "numeric_score": None,
                "full_diagnostic_path": "/resilience",
            },
        )
