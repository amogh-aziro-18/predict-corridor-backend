"""
Corridor resilience diagnostic (Phase 14.14).

Composes existing DashboardService + ResilienceAssessmentService + alerts +
work orders + asset registry into an operator-facing diagnostic.

Does NOT invent a numeric resilience score or a second health model.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.api.schemas.resilience_diagnostic import (
    DiagnosticSliceOut,
    ResilienceDiagnosticOut,
    ZoneResilienceDiagnosticOut,
)
from app.domain.enums import AlertStatus, WorkOrderStatus
from app.domain.repositories import (
    AlertRepository,
    AssetRepository,
    WorkOrderRepository,
    ZoneRepository,
)
from app.services.dashboard_service import (
    DashboardService,
    airport_condition_to_posture,
    buildings_condition_to_posture,
    communications_condition_to_posture,
    compose_corridor_posture,
    gas_condition_to_posture,
    power_condition_to_posture,
    rail_condition_to_posture,
    renewables_condition_to_posture,
    road_condition_to_posture,
    water_signals_to_posture,
)
from app.services.resilience_assessment_service import ResilienceAssessmentService

_NOTE = (
    "Corridor diagnostic composed from live Water/Power/Gas/Communications/Road/Buildings/"
    "Renewables/Airport/Rail dashboards, weather and environment impact assessments, open "
    "alerts, active work orders, and registry predictive fields. Categorical postures only "
    "— not a 0–100 resilience score. "
    "Overall posture = worst of (1) operational posture from the nine live utilities "
    "(unavailable utilities excluded from worst-of, never treated as healthy) and "
    "(2) weather + environment context. Operations alerts/WOs and dependency exposure "
    "are evidence-only and do not automatically elevate overall. "
    "Weather/AQI are corridor/zone-centroid context only — not per-asset sensors; "
    "they do not mutate Road, Buildings, Renewables, Airport, Rail, or other utility health. "
    "Forecast impact signals are not observed events; static weather_exposure/flood_risk "
    "labels remain planning metadata only. "
    "Zone rows compose operational posture from per-utility zone summaries "
    "(unavailable ≠ healthy); zone weather/environment use zone-anchor context only. "
    "Zone.health is registry metadata and is not used as a live resilience score. "
    "Power→Road, Power→Buildings, Power→Renewables, Power→Airport, Power→Rail, and "
    "Water→Airport dependency edges remain illustrative POC assumptions; Road, Buildings, "
    "Renewables, Airport, and Rail are dependent-only."
)

_ZONE_UTILITIES = (
    "water",
    "power",
    "gas",
    "communications",
    "road",
    "buildings",
    "renewables",
    "airport",
    "rail",
)

_ZONE_CONTEXT_NOTE = (
    "Weather/environment for this zone use Delhi zone-anchor coordinates — "
    "not per-asset sensors. Forecast signals are not observed events."
)


def _elevated_registry_risk(assets: list[Any]) -> list[Any]:
    """Registry risk / predicted-failure evidence — not a new ML run."""
    out: list[Any] = []
    for a in assets:
        if (a.risk or "").lower() in {"high", "critical"}:
            out.append(a)
            continue
        if a.predicted_failure_days is not None and float(a.predicted_failure_days) <= 14:
            out.append(a)
    return out

# Map dashboard DEGRADED → operator AT RISK (Phase 14.14 vocabulary).
_DASHBOARD_TO_OPERATOR = {
    "HEALTHY": "HEALTHY",
    "STABLE": "STABLE",
    "DEGRADED": "AT RISK",
    "CRITICAL": "CRITICAL",
    "UNAVAILABLE": "UNAVAILABLE",
}

_RESILIENCE_TO_OPERATOR = {
    "none": "HEALTHY",
    "low": "STABLE",
    "medium": "AT RISK",
    "high": "AT RISK",
    "critical": "CRITICAL",
}

_POSTURE_RANK = {
    "HEALTHY": 0,
    "STABLE": 1,
    "AT RISK": 2,
    "CRITICAL": 3,
    "UNAVAILABLE": -1,
}


def _worst(*postures: str) -> str:
    usable = [p for p in postures if p in _POSTURE_RANK and p != "UNAVAILABLE"]
    if not usable:
        return "UNAVAILABLE" if any(p == "UNAVAILABLE" for p in postures) else "STABLE"
    return max(usable, key=lambda p: _POSTURE_RANK.get(p, 0))


def _map_dashboard(posture: str) -> str:
    return _DASHBOARD_TO_OPERATOR.get((posture or "").upper(), "STABLE")


def _map_resilience(posture: str) -> str:
    return _RESILIENCE_TO_OPERATOR.get((posture or "").lower(), "STABLE")


def _context_posture_from_driver(
    driver: Any | None,
    *,
    inputs_available: bool,
) -> str:
    """
    Map weather/environment assessment driver to operator posture.

    Never substitutes ResilienceAssessment overall_posture for a missing driver
    (Stage 8.1 honesty). Missing/unavailable → UNAVAILABLE; do not fabricate risk.
    """
    if driver is not None:
        return _map_resilience(getattr(driver, "severity", None) or "none")
    if inputs_available:
        # Rare: inputs flagged available without a driver — no stress claimed.
        return "STABLE"
    return "UNAVAILABLE"


def _environmental_context_from_driver(
    driver: Any | None,
    *,
    inputs_available: bool,
    domain: str,
) -> tuple[dict[str, Any], list[str]]:
    """
    Stage 8.3 — enrich weather/environment diagnostic metrics from existing
    ResilienceAssessment driver evidence only (no second provider call).

    Missing evidence is omitted — never invented as zero healthy signals.
    """
    metrics: dict[str, Any] = {
        "available": bool(inputs_available and driver is not None),
        "contributes_to_overall_posture": True,
        "mutates_utility_health": False,
        "centroid_corridor_context": True,
        "domain": domain,
    }
    evidence: list[str] = []
    if driver is None:
        metrics["stale"] = False
        metrics["freshness"] = "unavailable" if not inputs_available else "unknown"
        evidence.append(
            f"{domain.capitalize()} impact assessment unavailable — "
            "corridor/zone-centroid context only; does not mutate utility health."
        )
        return metrics, evidence

    ev = driver.evidence if isinstance(getattr(driver, "evidence", None), dict) else {}
    stale = bool(ev.get("stale"))
    metrics["stale"] = stale
    metrics["freshness"] = "stale" if stale else ("fresh" if inputs_available else "unavailable")
    metrics["raw_severity"] = getattr(driver, "severity", None)
    if ev.get("provider") is not None:
        metrics["provider"] = ev.get("provider")
    if ev.get("cache_status") is not None:
        metrics["cache_status"] = ev.get("cache_status")
    if ev.get("aqi_standard") is not None:
        metrics["aqi_standard"] = ev.get("aqi_standard")

    summary_rows = list(ev.get("signal_summary") or [])
    kinds_from_rows: list[str] = []
    current_n = 0
    forecast_n = 0
    top_summaries: list[str] = []
    for row in summary_rows:
        if not isinstance(row, dict):
            continue
        kind = str(row.get("observation_kind") or "").strip().lower()
        if kind:
            kinds_from_rows.append(kind)
        if kind == "current":
            current_n += 1
        elif kind == "forecast":
            forecast_n += 1
        sig = str(row.get("signal_type") or "signal")
        sev = str(row.get("severity") or "none")
        kind_label = kind or "unknown"
        line = f"{sig} ({kind_label}) severity {sev}"
        if len(top_summaries) < 3:
            top_summaries.append(line)

    # Prefer explicit observation_kinds from driver when present; else derive.
    explicit_kinds = [
        str(k).strip().lower()
        for k in (ev.get("observation_kinds") or [])
        if str(k).strip()
    ]
    observation_kinds = sorted(set(explicit_kinds or kinds_from_rows))
    if observation_kinds:
        metrics["observation_kinds"] = observation_kinds
    # Only expose counts when signal_summary was present (do not invent zeros
    # from a bare signal_count with no breakdown).
    if summary_rows:
        metrics["current_signal_count"] = current_n
        metrics["forecast_signal_count"] = forecast_n
        metrics["signal_count"] = len(summary_rows)
    elif ev.get("signal_count") is not None:
        # Total only — no fabricated current/forecast split.
        try:
            metrics["signal_count"] = int(ev.get("signal_count"))
        except (TypeError, ValueError):
            pass

    if top_summaries:
        metrics["top_signal_summaries"] = top_summaries

    if getattr(driver, "explanation", None):
        evidence.append(str(driver.explanation))
    evidence.append(
        f"Freshness: {metrics['freshness']}"
        + (f" · provider {metrics['provider']}" if metrics.get("provider") else "")
    )
    if summary_rows:
        evidence.append(
            f"Signals: {current_n} current · {forecast_n} forecast "
            "(threshold breaches only — not fabricated)."
        )
    honesty = (
        "Corridor/zone-centroid environmental context — not per-asset sensors; "
        "does not mutate Water/Power/Gas/Communications/Road/Buildings/Renewables health. "
        "Forecast signals are not observed events."
    )
    # Keep up to 3 signal summaries, then always retain the honesty line.
    for line in top_summaries[:3]:
        if line not in evidence:
            evidence.append(line)
    evidence.append(honesty)
    return metrics, evidence[:7]


class ResilienceDiagnosticService:
    """Compose corridor diagnostic from existing backend state."""

    def __init__(self, db: Session) -> None:
        self._db = db
        self._dashboard = DashboardService(db)
        self._resilience = ResilienceAssessmentService(db)
        self._alerts = AlertRepository(db)
        self._work_orders = WorkOrderRepository(db)
        self._assets = AssetRepository(db)
        self._zones = ZoneRepository(db)

    def get_diagnostic(self, *, hours: int = 24) -> ResilienceDiagnosticOut:
        now = datetime.now(timezone.utc)
        hours = max(1, min(int(hours), 168))

        corridor = self._dashboard.corridor_dashboard()
        # Corridor-only weather/env assess — avoid 15s×zones Open-Meteo N+1 under master sim.
        resilience_ctx = self._resilience.get_context(hours=hours, include_zones=False)

        water_util = next((u for u in corridor.utilities if u.utility == "water"), None)
        power_util = next((u for u in corridor.utilities if u.utility == "power"), None)
        gas_util = next((u for u in corridor.utilities if u.utility == "gas"), None)
        communications_util = next(
            (u for u in corridor.utilities if u.utility == "communications"),
            None,
        )
        road_util = next((u for u in corridor.utilities if u.utility == "road"), None)
        buildings_util = next(
            (u for u in corridor.utilities if u.utility == "buildings"),
            None,
        )
        renewables_util = next(
            (u for u in corridor.utilities if u.utility == "renewables"),
            None,
        )
        airport_util = next(
            (u for u in corridor.utilities if u.utility == "airport"),
            None,
        )
        rail_util = next(
            (u for u in corridor.utilities if u.utility == "rail"),
            None,
        )

        active_alerts = [
            a
            for a in self._alerts.list(active_only=True)
            if a.status in {AlertStatus.OPEN.value, AlertStatus.ACKNOWLEDGED.value}
        ]
        critical_high_alerts = [
            a for a in active_alerts if (a.severity or "").lower() in {"critical", "high"}
        ]
        active_wos = [
            wo
            for wo in self._work_orders.list()
            if wo.status
            in {
                WorkOrderStatus.OPEN.value,
                WorkOrderStatus.ASSIGNED.value,
                WorkOrderStatus.IN_PROGRESS.value,
            }
        ]

        water_assets = self._assets.list(utility_kind="water")
        power_assets = self._assets.list(utility_kind="power")
        gas_assets = self._assets.list(utility_kind="gas")
        communications_assets = self._assets.list(utility_kind="communications")
        road_assets = self._assets.list(utility_kind="road")
        buildings_assets = self._assets.list(utility_kind="buildings")
        renewables_assets = self._assets.list(utility_kind="renewables")
        airport_assets = self._assets.list(utility_kind="airport")
        rail_assets = self._assets.list(utility_kind="rail")
        water_elevated_pdm = _elevated_registry_risk(water_assets)
        power_elevated_pdm = _elevated_registry_risk(power_assets)
        gas_elevated_risk = _elevated_registry_risk(gas_assets)
        communications_elevated_risk = _elevated_registry_risk(communications_assets)
        road_elevated_risk = _elevated_registry_risk(road_assets)
        buildings_elevated_risk = _elevated_registry_risk(buildings_assets)
        renewables_elevated_risk = _elevated_registry_risk(renewables_assets)
        airport_elevated_risk = _elevated_registry_risk(airport_assets)
        rail_elevated_risk = _elevated_registry_risk(rail_assets)

        weather_driver = next(
            (d for d in resilience_ctx.corridor.drivers if str(d.source) == "weather"),
            None,
        )
        env_driver = next(
            (d for d in resilience_ctx.corridor.drivers if str(d.source) == "environment"),
            None,
        )

        weather_posture = _context_posture_from_driver(
            weather_driver,
            inputs_available=bool(
                resilience_ctx.corridor.inputs_available.weather_available
            ),
        )
        env_posture = _context_posture_from_driver(
            env_driver,
            inputs_available=bool(
                resilience_ctx.corridor.inputs_available.environment_available
            ),
        )
        # Operational posture reuses corridor compose_corridor_posture (nine utilities).
        operational_posture = _map_dashboard(corridor.overall_posture)

        water_posture = _map_dashboard(water_util.posture if water_util else "UNAVAILABLE")
        power_posture = _map_dashboard(power_util.posture if power_util else "UNAVAILABLE")
        gas_posture = _map_dashboard(gas_util.posture if gas_util else "UNAVAILABLE")
        communications_posture = _map_dashboard(
            communications_util.posture if communications_util else "UNAVAILABLE"
        )
        road_posture = _map_dashboard(road_util.posture if road_util else "UNAVAILABLE")
        buildings_posture = _map_dashboard(
            buildings_util.posture if buildings_util else "UNAVAILABLE"
        )
        renewables_posture = _map_dashboard(
            renewables_util.posture if renewables_util else "UNAVAILABLE"
        )
        airport_posture = _map_dashboard(
            airport_util.posture if airport_util else "UNAVAILABLE"
        )
        rail_posture = _map_dashboard(
            rail_util.posture if rail_util else "UNAVAILABLE"
        )

        utility_postures = [
            water_posture,
            power_posture,
            gas_posture,
            communications_posture,
            road_posture,
            buildings_posture,
            renewables_posture,
            airport_posture,
            rail_posture,
        ]
        utilities_available = sum(1 for p in utility_postures if p != "UNAVAILABLE")
        utilities_unavailable = sum(1 for p in utility_postures if p == "UNAVAILABLE")

        # Predictive note may elevate Power slice presentation without inventing ML.
        # Slice-local only — does not re-enter overall (Stage 8.1).
        power_slice_posture = power_posture
        if (
            power_elevated_pdm
            and power_posture != "UNAVAILABLE"
            and _POSTURE_RANK.get(power_posture, 0) < _POSTURE_RANK["AT RISK"]
        ):
            power_slice_posture = "AT RISK"

        # Registry risk may elevate Gas/Comm/Road/Buildings/Renewables/Airport/Rail slice
        # presentation — no new scoring model.
        gas_slice_posture = gas_posture
        if (
            gas_elevated_risk
            and gas_posture != "UNAVAILABLE"
            and _POSTURE_RANK.get(gas_posture, 0) < _POSTURE_RANK["AT RISK"]
        ):
            gas_slice_posture = "AT RISK"
        communications_slice_posture = communications_posture
        if (
            communications_elevated_risk
            and communications_posture != "UNAVAILABLE"
            and _POSTURE_RANK.get(communications_posture, 0) < _POSTURE_RANK["AT RISK"]
        ):
            communications_slice_posture = "AT RISK"
        road_slice_posture = road_posture
        if (
            road_elevated_risk
            and road_posture != "UNAVAILABLE"
            and _POSTURE_RANK.get(road_posture, 0) < _POSTURE_RANK["AT RISK"]
        ):
            road_slice_posture = "AT RISK"
        buildings_slice_posture = buildings_posture
        if (
            buildings_elevated_risk
            and buildings_posture != "UNAVAILABLE"
            and _POSTURE_RANK.get(buildings_posture, 0) < _POSTURE_RANK["AT RISK"]
        ):
            buildings_slice_posture = "AT RISK"
        renewables_slice_posture = renewables_posture
        if (
            renewables_elevated_risk
            and renewables_posture != "UNAVAILABLE"
            and _POSTURE_RANK.get(renewables_posture, 0) < _POSTURE_RANK["AT RISK"]
        ):
            renewables_slice_posture = "AT RISK"
        airport_slice_posture = airport_posture
        if (
            airport_elevated_risk
            and airport_posture != "UNAVAILABLE"
            and _POSTURE_RANK.get(airport_posture, 0) < _POSTURE_RANK["AT RISK"]
        ):
            airport_slice_posture = "AT RISK"
        rail_slice_posture = rail_posture
        if (
            rail_elevated_risk
            and rail_posture != "UNAVAILABLE"
            and _POSTURE_RANK.get(rail_posture, 0) < _POSTURE_RANK["AT RISK"]
        ):
            rail_slice_posture = "AT RISK"

        # Stage 8.1 — overall = worst(operational, weather, environment).
        # Do not also fold the nine utility slices (already inside operational_posture).
        # Operations alerts/WOs and dependency exposure stay out of this calculation.
        overall = _worst(operational_posture, weather_posture, env_posture)

        weather_metrics, weather_evidence = _environmental_context_from_driver(
            weather_driver,
            inputs_available=bool(
                resilience_ctx.corridor.inputs_available.weather_available
            ),
            domain="weather",
        )
        weather_metrics["forecast_hours"] = hours
        weather_metrics["inputs_stale"] = bool(resilience_ctx.corridor.inputs_stale)

        env_metrics, env_evidence = _environmental_context_from_driver(
            env_driver,
            inputs_available=bool(
                resilience_ctx.corridor.inputs_available.environment_available
            ),
            domain="environment",
        )
        env_metrics["forecast_hours"] = hours
        env_metrics["inputs_stale"] = bool(resilience_ctx.corridor.inputs_stale)

        slices: list[DiagnosticSliceOut] = [
            DiagnosticSliceOut(
                id="water",
                label="Water",
                posture=water_posture,
                kind="operational",
                summary=(
                    f"Live Water posture {water_posture} from dashboard "
                    f"(health {water_util.overall_health:.1f}%, "
                    f"{water_util.active_alerts} active alerts)."
                    if water_util and water_util.available
                    else "Water utility unavailable."
                ),
                metrics={
                    "health": water_util.overall_health if water_util else None,
                    "active_alerts": water_util.active_alerts if water_util else 0,
                    "critical_assets": water_util.critical_assets if water_util else 0,
                    "asset_count": water_util.asset_count if water_util else 0,
                    "elevated_maintenance_risk_assets": len(water_elevated_pdm),
                },
                evidence=[
                    f"{len(water_elevated_pdm)} Water asset(s) with elevated registry maintenance risk"
                    if water_elevated_pdm
                    else "No Water assets with elevated registry maintenance risk"
                ],
            ),
            DiagnosticSliceOut(
                id="power",
                label="Power",
                posture=power_slice_posture,
                kind="operational",
                summary=(
                    f"Live Power posture {power_slice_posture} "
                    f"(condition {power_util.overall_condition}, "
                    f"health {power_util.overall_health:.1f}%, "
                    f"{power_util.active_alerts} active alerts)."
                    if power_util and power_util.available
                    else "Power utility unavailable."
                ),
                metrics={
                    "health": power_util.overall_health if power_util else None,
                    "condition": power_util.overall_condition if power_util else None,
                    "active_alerts": power_util.active_alerts if power_util else 0,
                    "critical_assets": power_util.critical_assets if power_util else 0,
                    "asset_count": power_util.asset_count if power_util else 0,
                    "elevated_maintenance_risk_assets": len(power_elevated_pdm),
                },
                evidence=[
                    (
                        f"{len(power_elevated_pdm)} Power asset(s) currently have elevated "
                        "predictive/registry maintenance risk"
                    )
                    if power_elevated_pdm
                    else "No Power assets with elevated registry maintenance risk"
                ],
            ),
            DiagnosticSliceOut(
                id="gas",
                label="Gas",
                posture=gas_slice_posture,
                kind="operational",
                summary=(
                    f"Live Gas posture {gas_slice_posture} "
                    f"(condition {gas_util.overall_condition or 'unknown'}, "
                    f"health {(gas_util.overall_health or 0.0):.1f}%, "
                    f"{gas_util.active_alerts} active alerts)."
                    if gas_util and gas_util.available
                    else "Gas utility unavailable."
                ),
                metrics={
                    "health": gas_util.overall_health if gas_util else None,
                    "condition": gas_util.overall_condition if gas_util else None,
                    "active_alerts": gas_util.active_alerts if gas_util else 0,
                    "critical_assets": gas_util.critical_assets if gas_util else 0,
                    "asset_count": gas_util.asset_count if gas_util else 0,
                    "elevated_registry_risk_assets": len(gas_elevated_risk),
                },
                evidence=[
                    (
                        f"{len(gas_elevated_risk)} Gas asset(s) with elevated registry risk"
                    )
                    if gas_elevated_risk
                    else "No Gas assets with elevated registry risk"
                ],
            ),
            DiagnosticSliceOut(
                id="communications",
                label="Communications",
                posture=communications_slice_posture,
                kind="operational",
                summary=(
                    f"Live Communications posture {communications_slice_posture} "
                    f"(condition {communications_util.overall_condition or 'unknown'}, "
                    f"health {(communications_util.overall_health or 0.0):.1f}%, "
                    f"{communications_util.active_alerts} active alerts, "
                    f"{communications_util.asset_count} assets)."
                    if communications_util and communications_util.available
                    else "Communications utility unavailable."
                ),
                metrics={
                    "health": (
                        communications_util.overall_health if communications_util else None
                    ),
                    "condition": (
                        communications_util.overall_condition if communications_util else None
                    ),
                    "active_alerts": (
                        communications_util.active_alerts if communications_util else 0
                    ),
                    "critical_assets": (
                        communications_util.critical_assets if communications_util else 0
                    ),
                    "asset_count": (
                        communications_util.asset_count if communications_util else 0
                    ),
                    "elevated_registry_risk_assets": len(communications_elevated_risk),
                },
                evidence=[
                    (
                        f"{len(communications_elevated_risk)} Communications asset(s) with "
                        "elevated registry risk"
                    )
                    if communications_elevated_risk
                    else "No Communications assets with elevated registry risk",
                    "Communications has no ML/forecast model in this phase — "
                    "condition and alerts are rule-based from live telemetry.",
                ],
            ),
            DiagnosticSliceOut(
                id="road",
                label="Road",
                posture=road_slice_posture,
                kind="operational",
                summary=(
                    (
                        f"Live Road posture {road_slice_posture} "
                        f"(condition {road_util.overall_condition or 'unknown'}, "
                        f"health {f'{road_util.overall_health:.1f}%' if road_util.overall_health is not None else 'n/a'}, "
                        f"{road_util.active_alerts} active alerts, "
                        f"{road_util.asset_count} assets · api_status={road_util.api_status})."
                    )
                    if road_util and road_util.available
                    else (
                        f"Road utility unavailable or insufficient telemetry "
                        f"(api_status={getattr(road_util, 'api_status', 'unknown')})."
                        if road_util
                        else "Road utility unavailable."
                    )
                ),
                metrics={
                    "utility_kind": "road",
                    "health": road_util.overall_health if road_util else None,
                    "condition": road_util.overall_condition if road_util else None,
                    "active_alerts": road_util.active_alerts if road_util else 0,
                    "critical_assets": road_util.critical_assets if road_util else 0,
                    "asset_count": road_util.asset_count if road_util else 0,
                    "api_status": road_util.api_status if road_util else None,
                    "available": bool(road_util and road_util.available),
                    "elevated_registry_risk_assets": len(road_elevated_risk),
                },
                evidence=[
                    (
                        f"{len(road_elevated_risk)} Road asset(s) with elevated registry risk"
                    )
                    if road_elevated_risk
                    else "No Road assets with elevated registry risk",
                    "Road posture is composed from GET /dashboard/road (live telemetry "
                    "condition assessment) — not weather/AQI and not a numeric resilience score.",
                    "Road congestion forecasting and Digital Twin projections are separate "
                    "surfaces; this diagnostic does not re-run those models.",
                ],
            ),
            DiagnosticSliceOut(
                id="buildings",
                label="Buildings",
                posture=buildings_slice_posture,
                kind="operational",
                summary=(
                    (
                        f"Live Buildings posture {buildings_slice_posture} "
                        f"(condition {buildings_util.overall_condition or 'unknown'}, "
                        f"health {f'{buildings_util.overall_health:.1f}%' if buildings_util.overall_health is not None else 'n/a'}, "
                        f"{buildings_util.active_alerts} active alerts, "
                        f"{buildings_util.asset_count} assets · api_status={buildings_util.api_status})."
                    )
                    if buildings_util and buildings_util.available
                    else (
                        f"Buildings utility unavailable or insufficient telemetry "
                        f"(api_status={getattr(buildings_util, 'api_status', 'unknown')})."
                        if buildings_util
                        else "Buildings utility unavailable."
                    )
                ),
                metrics={
                    "utility_kind": "buildings",
                    "health": buildings_util.overall_health if buildings_util else None,
                    "condition": buildings_util.overall_condition if buildings_util else None,
                    "active_alerts": buildings_util.active_alerts if buildings_util else 0,
                    "critical_assets": buildings_util.critical_assets if buildings_util else 0,
                    "asset_count": buildings_util.asset_count if buildings_util else 0,
                    "api_status": buildings_util.api_status if buildings_util else None,
                    "available": bool(buildings_util and buildings_util.available),
                    "elevated_registry_risk_assets": len(buildings_elevated_risk),
                },
                evidence=[
                    (
                        f"{len(buildings_elevated_risk)} Buildings asset(s) with elevated "
                        "registry risk"
                    )
                    if buildings_elevated_risk
                    else "No Buildings assets with elevated registry risk",
                    "Buildings posture is composed from GET /dashboard/buildings (live "
                    "telemetry rule-based condition) — not weather/AQI, not ML, and not a "
                    "numeric resilience score.",
                    "Buildings Digital Twin parameter projections are a separate surface; "
                    "this diagnostic does not re-run those models.",
                ],
            ),
            DiagnosticSliceOut(
                id="renewables",
                label="Renewables",
                posture=renewables_slice_posture,
                kind="operational",
                summary=(
                    (
                        f"Live Renewables posture {renewables_slice_posture} "
                        f"(condition {renewables_util.overall_condition or 'unknown'}, "
                        f"health {f'{renewables_util.overall_health:.1f}%' if renewables_util.overall_health is not None else 'n/a'}, "
                        f"{renewables_util.active_alerts} active alerts, "
                        f"{renewables_util.asset_count} assets · api_status={renewables_util.api_status})."
                    )
                    if renewables_util and renewables_util.available
                    else (
                        f"Renewables utility unavailable or insufficient telemetry "
                        f"(api_status={getattr(renewables_util, 'api_status', 'unknown')})."
                        if renewables_util
                        else "Renewables utility unavailable."
                    )
                ),
                metrics={
                    "utility_kind": "renewables",
                    "health": renewables_util.overall_health if renewables_util else None,
                    "condition": (
                        renewables_util.overall_condition if renewables_util else None
                    ),
                    "active_alerts": renewables_util.active_alerts if renewables_util else 0,
                    "critical_assets": (
                        renewables_util.critical_assets if renewables_util else 0
                    ),
                    "asset_count": renewables_util.asset_count if renewables_util else 0,
                    "api_status": renewables_util.api_status if renewables_util else None,
                    "available": bool(renewables_util and renewables_util.available),
                    "elevated_registry_risk_assets": len(renewables_elevated_risk),
                },
                evidence=[
                    (
                        f"{len(renewables_elevated_risk)} Renewables asset(s) with elevated "
                        "registry risk"
                    )
                    if renewables_elevated_risk
                    else "No Renewables assets with elevated registry risk",
                    "Renewables posture is composed from GET /dashboard/renewables (live "
                    "telemetry rule-based condition) — not weather/AQI, not ML, and not a "
                    "numeric resilience score. Weather/env remain context only and do not "
                    "write Renewables asset health.",
                    "Renewables Digital Twin parameter projections are a separate surface; "
                    "this diagnostic does not re-run those models.",
                ],
            ),
            DiagnosticSliceOut(
                id="airport",
                label="Airport",
                posture=airport_slice_posture,
                kind="operational",
                summary=(
                    (
                        f"Live Airport posture {airport_slice_posture} "
                        f"(condition {airport_util.overall_condition or 'unknown'}, "
                        f"health {f'{airport_util.overall_health:.1f}%' if airport_util.overall_health is not None else 'n/a'}, "
                        f"{airport_util.active_alerts} active alerts, "
                        f"{airport_util.asset_count} assets · api_status={airport_util.api_status})."
                    )
                    if airport_util and airport_util.available
                    else (
                        f"Airport utility unavailable or insufficient telemetry "
                        f"(api_status={getattr(airport_util, 'api_status', 'unknown')})."
                        if airport_util
                        else "Airport utility unavailable."
                    )
                ),
                metrics={
                    "utility_kind": "airport",
                    "health": airport_util.overall_health if airport_util else None,
                    "condition": (
                        airport_util.overall_condition if airport_util else None
                    ),
                    "active_alerts": airport_util.active_alerts if airport_util else 0,
                    "critical_assets": (
                        airport_util.critical_assets if airport_util else 0
                    ),
                    "asset_count": airport_util.asset_count if airport_util else 0,
                    "api_status": airport_util.api_status if airport_util else None,
                    "available": bool(airport_util and airport_util.available),
                    "elevated_registry_risk_assets": len(airport_elevated_risk),
                },
                evidence=[
                    (
                        f"{len(airport_elevated_risk)} Airport asset(s) with elevated "
                        "registry risk"
                    )
                    if airport_elevated_risk
                    else "No Airport assets with elevated registry risk",
                    "Airport posture is composed from GET /dashboard/airport (live "
                    "telemetry rule-based condition) — not weather/AQI, not ML, and not a "
                    "numeric resilience score. Weather/env remain context only and do not "
                    "write Airport asset health.",
                    "Airport Digital Twin parameter projections are a separate surface; "
                    "this diagnostic does not re-run those models.",
                ],
            ),
            DiagnosticSliceOut(
                id="rail",
                label="Rail",
                posture=rail_slice_posture,
                kind="operational",
                summary=(
                    (
                        f"Live Rail posture {rail_slice_posture} "
                        f"(condition {rail_util.overall_condition or 'unknown'}, "
                        f"health {f'{rail_util.overall_health:.1f}%' if rail_util.overall_health is not None else 'n/a'}, "
                        f"{rail_util.active_alerts} active alerts, "
                        f"{rail_util.asset_count} assets · api_status={rail_util.api_status})."
                    )
                    if rail_util and rail_util.available
                    else (
                        f"Rail utility unavailable or insufficient telemetry "
                        f"(api_status={getattr(rail_util, 'api_status', 'unknown')})."
                        if rail_util
                        else "Rail utility unavailable."
                    )
                ),
                metrics={
                    "utility_kind": "rail",
                    "health": rail_util.overall_health if rail_util else None,
                    "condition": (
                        rail_util.overall_condition if rail_util else None
                    ),
                    "active_alerts": rail_util.active_alerts if rail_util else 0,
                    "critical_assets": (
                        rail_util.critical_assets if rail_util else 0
                    ),
                    "asset_count": rail_util.asset_count if rail_util else 0,
                    "api_status": rail_util.api_status if rail_util else None,
                    "available": bool(rail_util and rail_util.available),
                    "elevated_registry_risk_assets": len(rail_elevated_risk),
                },
                evidence=[
                    (
                        f"{len(rail_elevated_risk)} Rail asset(s) with elevated "
                        "registry risk"
                    )
                    if rail_elevated_risk
                    else "No Rail assets with elevated registry risk",
                    "Rail posture is composed from GET /dashboard/rail (live "
                    "telemetry rule-based condition) — not weather/AQI, not ML, and not a "
                    "numeric resilience score. Weather/env remain context only and do not "
                    "write Rail asset health.",
                    "Rail Digital Twin parameter projections are a separate surface; "
                    "this diagnostic does not re-run those models.",
                ],
            ),
            DiagnosticSliceOut(
                id="environment",
                label="Environment",
                posture=env_posture,
                kind="environmental",
                summary=(
                    env_driver.explanation
                    if env_driver
                    else (
                        "Environment impact assessment unavailable — not treated as healthy."
                        if env_posture == "UNAVAILABLE"
                        else "Environment impact assessment reporting none."
                    )
                ),
                metrics=env_metrics,
                evidence=env_evidence,
            ),
            DiagnosticSliceOut(
                id="weather",
                label="Weather",
                posture=weather_posture,
                kind="weather",
                summary=(
                    weather_driver.explanation
                    if weather_driver
                    else (
                        "Weather impact assessment unavailable — not substituted "
                        "from corridor assessment overall posture."
                        if weather_posture == "UNAVAILABLE"
                        else "Weather impact assessment reporting none."
                    )
                ),
                metrics=weather_metrics,
                evidence=weather_evidence,
            ),
            DiagnosticSliceOut(
                id="operations",
                label="Operations",
                posture=self._operations_posture(critical_high_alerts, active_wos),
                kind="operations",
                summary=(
                    f"{len(critical_high_alerts)} critical/high open alerts · "
                    f"{len(active_wos)} active work orders. "
                    "Evidence only — does not automatically elevate overall corridor posture."
                ),
                metrics={
                    "critical_high_alerts": len(critical_high_alerts),
                    "open_alerts_total": len(active_alerts),
                    "active_work_orders": len(active_wos),
                    "contributes_to_overall_posture": False,
                },
                evidence=[
                    f"Alert {a.id}: {a.severity} · {a.title}"
                    for a in critical_high_alerts[:5]
                ]
                + [
                    f"WO {wo.id}: {wo.status} · {wo.title}"
                    for wo in active_wos[:5]
                ],
            ),
        ]

        # Phase 16.5 — dependency exposure from resilience assessment (evidence only).
        dep_driver = next(
            (
                d
                for d in resilience_ctx.corridor.drivers
                if str(d.source) == "dependency_exposure"
            ),
            None,
        )
        if dep_driver is not None:
            dep_ev = dep_driver.evidence if isinstance(dep_driver.evidence, dict) else {}
            exposures = list(dep_ev.get("exposures") or [])
            dep_evidence: list[str] = []
            for exp in exposures[:5]:
                src = str(exp.get("source_asset_id") or "")
                sutil = str(exp.get("source_utility") or "")
                scond = str(exp.get("condition") or "")
                for row in list(exp.get("affected_assets") or [])[:4]:
                    dep_evidence.append(
                        f"Source {src} ({sutil}, {scond}) → "
                        f"{row.get('asset_id')} ({row.get('utility')}/{row.get('zone')}) "
                        "via supplies — potential downstream exposure"
                    )
            if not dep_evidence and dep_driver.explanation:
                dep_evidence = [dep_driver.explanation]
            dep_evidence.append(
                "Illustrative POC dependency assumptions — not verified physical "
                "electrical / facility topology. Road, Buildings, Renewables, Airport, and "
                "Rail are dependent-only (Power → Road / Power → Buildings / Power → "
                "Renewables / Power → Airport / Power → Rail / Water → Airport edges)."
            )
            slices.append(
                DiagnosticSliceOut(
                    id="dependency_exposure",
                    label="Dependency exposure",
                    # Informational — does not drive corridor overall_posture math.
                    posture="STABLE",
                    kind="operations",
                    summary=(
                        f"{int(dep_ev.get('exposure_count') or len(exposures))} critical/unavailable "
                        f"source(s) with modeled cross-utility downstream exposure. "
                        "Hypothetical only — does not elevate corridor resilience posture."
                    ),
                    metrics={
                        "exposure_count": dep_ev.get("exposure_count"),
                        "source_asset_ids": dep_ev.get("source_asset_ids") or [],
                        "affected_utilities": dep_ev.get("affected_utilities") or [],
                        "affected_zones": dep_ev.get("affected_zones") or [],
                        "affected_asset_ids": dep_ev.get("affected_asset_ids") or [],
                        "hypothetical": True,
                        "contributes_to_overall_posture": False,
                        "illustrative_poc": True,
                        "assumption_note": (
                            "Illustrative POC dependency assumptions — not verified "
                            "physical electrical topology."
                        ),
                    },
                    evidence=dep_evidence,
                )
            )

        why_bullets = self._why_bullets(
            overall=overall,
            water_posture=water_posture,
            power_posture=power_slice_posture,
            gas_posture=gas_slice_posture,
            communications_posture=communications_slice_posture,
            road_posture=road_slice_posture,
            buildings_posture=buildings_slice_posture,
            renewables_posture=renewables_slice_posture,
            airport_posture=airport_slice_posture,
            rail_posture=rail_slice_posture,
            weather_posture=weather_posture,
            env_posture=env_posture,
            power_elevated=len(power_elevated_pdm),
            water_elevated=len(water_elevated_pdm),
            gas_elevated=len(gas_elevated_risk),
            communications_elevated=len(communications_elevated_risk),
            road_elevated=len(road_elevated_risk),
            buildings_elevated=len(buildings_elevated_risk),
            renewables_elevated=len(renewables_elevated_risk),
            airport_elevated=len(airport_elevated_risk),
            rail_elevated=len(rail_elevated_risk),
            critical_high_alerts=len(critical_high_alerts),
            active_wos=len(active_wos),
            corridor_drivers=list(corridor.drivers),
            dependency_explanation=dep_driver.explanation if dep_driver else None,
        )
        agg_prefix = (
            f"The corridor is in {overall} posture "
            f"(worst of operational={operational_posture}, "
            f"weather={weather_posture}, environment={env_posture}; "
            f"{utilities_available} utilities available, "
            f"{utilities_unavailable} unavailable — unavailable never counted as healthy). "
        )
        why = (
            agg_prefix + " ".join(why_bullets[:2])
            if why_bullets
            else (
                agg_prefix
                + "Operational posture is the worst of live Water, Power, Gas, "
                "Communications, Road, Buildings, Renewables, Airport, and Rail dashboards."
            )
        )

        predictive_notes: list[str] = []
        if power_elevated_pdm:
            predictive_notes.append(
                f"Power predictive/registry risk elevated on "
                f"{len(power_elevated_pdm)} asset(s) "
                f"({', '.join(a.id for a in power_elevated_pdm[:4])}"
                f"{'…' if len(power_elevated_pdm) > 4 else ''}). "
                "GIS/Command Center show live PdM separately — diagnostic does not re-run ML."
            )
        if water_elevated_pdm:
            predictive_notes.append(
                f"Water registry maintenance risk elevated on {len(water_elevated_pdm)} asset(s)."
            )
        if gas_elevated_risk:
            predictive_notes.append(
                f"Gas registry risk elevated on {len(gas_elevated_risk)} asset(s)."
            )
        if communications_elevated_risk:
            predictive_notes.append(
                f"Communications registry risk elevated on "
                f"{len(communications_elevated_risk)} asset(s)."
            )
        if road_elevated_risk:
            predictive_notes.append(
                f"Road registry risk elevated on {len(road_elevated_risk)} asset(s). "
                "Road has no PdM/XGBoost model — registry fields only."
            )
        if buildings_elevated_risk:
            predictive_notes.append(
                f"Buildings registry risk elevated on {len(buildings_elevated_risk)} "
                "asset(s). Buildings has no PdM/ML model — registry fields only."
            )
        if renewables_elevated_risk:
            predictive_notes.append(
                f"Renewables registry risk elevated on {len(renewables_elevated_risk)} "
                "asset(s). Renewables has no PdM/ML model — registry fields only; "
                "weather/env do not write Renewables health."
            )
        if airport_elevated_risk:
            predictive_notes.append(
                f"Airport registry risk elevated on {len(airport_elevated_risk)} "
                "asset(s). Airport has no PdM/ML model — registry fields only; "
                "weather/env do not write Airport health."
            )
        if rail_elevated_risk:
            predictive_notes.append(
                f"Rail registry risk elevated on {len(rail_elevated_risk)} "
                "asset(s). Rail has no PdM/ML model — registry fields only; "
                "weather/env do not write Rail health."
            )

        zones = self._compose_zone_diagnostics(resilience_ctx=resilience_ctx)

        return ResilienceDiagnosticOut(
            overall_posture=overall,
            why=why,
            why_bullets=why_bullets,
            slices=slices,
            environmental_context_posture=env_posture,
            weather_context_posture=weather_posture,
            operational_posture=operational_posture,
            predictive_notes=predictive_notes,
            utilities_available=utilities_available,
            utilities_unavailable=utilities_unavailable,
            zones=zones,
            assessed_at=now,
            note=_NOTE,
        )

    def _compose_zone_diagnostics(
        self,
        *,
        resilience_ctx: Any,
    ) -> list[ZoneResilienceDiagnosticOut]:
        """
        Stage 8.4 — operational posture per zone from existing utility zone summaries.

        Reuses water_signals_to_posture / *_condition_to_posture and
        compose_corridor_posture. Does not invent scores or use Zone.health.
        """
        water = self._dashboard.water_dashboard()
        power = self._dashboard.power_dashboard()
        gas = self._dashboard.gas_dashboard()
        communications = self._dashboard.communications_dashboard()
        road = self._dashboard.road_dashboard()
        buildings = self._dashboard.buildings_dashboard()
        renewables = self._dashboard.renewables_dashboard()
        airport = self._dashboard.airport_dashboard()
        rail = self._dashboard.rail_dashboard()

        water_by_zone = {z.zone_id: z for z in water.zone_summary}
        power_by_zone = {z.zone_id: z for z in power.zone_summary}
        gas_by_zone = {z.zone_id: z for z in gas.zone_summary}
        communications_by_zone = {z.zone_id: z for z in communications.zone_summary}
        road_by_zone = {z.zone_id: z for z in road.zone_summary}
        buildings_by_zone = {z.zone_id: z for z in buildings.zone_summary}
        renewables_by_zone = {z.zone_id: z for z in renewables.zone_summary}
        airport_by_zone = {z.zone_id: z for z in airport.zone_summary}
        rail_by_zone = {z.zone_id: z for z in rail.zone_summary}

        zone_assess_by_id = {
            z.zone_id: z for z in (resilience_ctx.zones or []) if getattr(z, "zone_id", None)
        }

        registry_zones = list(self._zones.list())
        if not registry_zones:
            # Fall back to union of dashboard zone ids when registry empty (tests).
            zone_ids = sorted(
                set(water_by_zone)
                | set(power_by_zone)
                | set(gas_by_zone)
                | set(communications_by_zone)
                | set(road_by_zone)
                | set(buildings_by_zone)
                | set(renewables_by_zone)
                | set(airport_by_zone)
                | set(rail_by_zone)
            )
            registry_meta = {zid: zid for zid in zone_ids}
        else:
            zone_ids = [z.id for z in registry_zones]
            registry_meta = {z.id: z.name for z in registry_zones}

        rows: list[ZoneResilienceDiagnosticOut] = []
        for zone_id in zone_ids:
            utility_dash_postures: dict[str, str] = {}

            wz = water_by_zone.get(zone_id)
            if wz is None or int(wz.asset_count or 0) <= 0:
                utility_dash_postures["water"] = "UNAVAILABLE"
            else:
                utility_dash_postures["water"] = water_signals_to_posture(
                    overall_health=float(wz.average_health),
                    critical_assets=int(wz.degraded_assets or 0),
                    active_alerts=0,
                    api_status=str(water.api_status),
                )

            for utility, by_zone, dash, mapper in (
                ("power", power_by_zone, power, power_condition_to_posture),
                ("gas", gas_by_zone, gas, gas_condition_to_posture),
                ("communications", communications_by_zone, communications, communications_condition_to_posture),
                ("road", road_by_zone, road, road_condition_to_posture),
                ("buildings", buildings_by_zone, buildings, buildings_condition_to_posture),
                ("renewables", renewables_by_zone, renewables, renewables_condition_to_posture),
                ("airport", airport_by_zone, airport, airport_condition_to_posture),
                ("rail", rail_by_zone, rail, rail_condition_to_posture),
            ):
                zz = by_zone.get(zone_id)
                if zz is None or int(zz.asset_count or 0) <= 0:
                    utility_dash_postures[utility] = "UNAVAILABLE"
                else:
                    utility_dash_postures[utility] = mapper(
                        zz.overall_condition,
                        api_status=str(dash.api_status),
                    )

            composed = compose_corridor_posture(
                [utility_dash_postures[u] for u in _ZONE_UTILITIES]
            )
            operational = _map_dashboard(composed)
            operator_postures = {
                u: _map_dashboard(utility_dash_postures[u]) for u in _ZONE_UTILITIES
            }
            unavailable = [
                u for u, p in operator_postures.items() if p == "UNAVAILABLE"
            ]

            weather_ctx: str | None = None
            env_ctx: str | None = None
            dep_hints: list[str] = []
            # Prefer per-zone assess when present; else reuse corridor context
            # (diagnostic uses include_zones=False for latency).
            zone_assess = zone_assess_by_id.get(zone_id) or getattr(
                resilience_ctx, "corridor", None
            )
            if zone_assess is not None:
                w_driver = next(
                    (d for d in zone_assess.drivers if str(d.source) == "weather"),
                    None,
                )
                e_driver = next(
                    (d for d in zone_assess.drivers if str(d.source) == "environment"),
                    None,
                )
                inputs_avail = getattr(zone_assess, "inputs_available", None)
                weather_ctx = _context_posture_from_driver(
                    w_driver,
                    inputs_available=bool(
                        getattr(inputs_avail, "weather_available", False)
                    ),
                )
                env_ctx = _context_posture_from_driver(
                    e_driver,
                    inputs_available=bool(
                        getattr(inputs_avail, "environment_available", False)
                    ),
                )
                dep_driver = next(
                    (
                        d
                        for d in zone_assess.drivers
                        if str(d.source) == "dependency_exposure"
                    ),
                    None,
                )
                if dep_driver is not None:
                    ev = (
                        dep_driver.evidence
                        if isinstance(getattr(dep_driver, "evidence", None), dict)
                        else {}
                    )
                    hint_zones: set[str] = set()
                    for z in ev.get("affected_zones") or []:
                        if z:
                            hint_zones.add(str(z))
                    for exposure in ev.get("exposures") or []:
                        if not isinstance(exposure, dict):
                            continue
                        src = exposure.get("source_zone")
                        if src:
                            hint_zones.add(str(src))
                        for dep in exposure.get("affected_assets") or []:
                            if isinstance(dep, dict) and dep.get("zone"):
                                hint_zones.add(str(dep["zone"]))
                    # Hints are related zones from real exposure evidence only.
                    dep_hints = sorted(hint_zones)

            zone_name = registry_meta.get(zone_id)
            if zone_name == zone_id:
                # Prefer a dashboard label when registry only had the id.
                for src in (
                    water_by_zone,
                    power_by_zone,
                    gas_by_zone,
                    communications_by_zone,
                    road_by_zone,
                    buildings_by_zone,
                    renewables_by_zone,
                    airport_by_zone,
                    rail_by_zone,
                ):
                    row = src.get(zone_id)
                    if row is not None and getattr(row, "zone_name", None):
                        zone_name = row.zone_name
                        break

            rows.append(
                ZoneResilienceDiagnosticOut(
                    zone_id=zone_id,
                    zone_name=zone_name,
                    operational_posture=operational,
                    utility_postures=operator_postures,
                    unavailable_utilities=unavailable,
                    dependency_zones_hint=dep_hints,
                    weather_context_posture=weather_ctx,
                    environmental_context_posture=env_ctx,
                    context_note=_ZONE_CONTEXT_NOTE,
                )
            )
        return rows

    @staticmethod
    def _operations_posture(critical_high: list[Any], active_wos: list[Any]) -> str:
        crit = sum(1 for a in critical_high if (a.severity or "").lower() == "critical")
        if crit >= 1:
            return "CRITICAL"
        if len(critical_high) >= 2 or (critical_high and active_wos):
            return "AT RISK"
        if critical_high or active_wos:
            return "STABLE"
        return "HEALTHY"

    @staticmethod
    def _why_bullets(
        *,
        overall: str,
        water_posture: str,
        power_posture: str,
        gas_posture: str,
        communications_posture: str,
        road_posture: str = "STABLE",
        buildings_posture: str = "STABLE",
        renewables_posture: str = "STABLE",
        airport_posture: str = "STABLE",
        rail_posture: str = "STABLE",
        weather_posture: str,
        env_posture: str,
        power_elevated: int,
        water_elevated: int,
        gas_elevated: int,
        communications_elevated: int,
        road_elevated: int = 0,
        buildings_elevated: int = 0,
        renewables_elevated: int = 0,
        airport_elevated: int = 0,
        rail_elevated: int = 0,
        critical_high_alerts: int,
        active_wos: int,
        corridor_drivers: list[str],
        dependency_explanation: str | None = None,
    ) -> list[str]:
        bullets: list[str] = []
        bullets.extend(corridor_drivers[:4])
        if dependency_explanation:
            bullets.append(dependency_explanation)
        if power_elevated:
            bullets.append(
                f"Power resilience is reduced because {power_elevated} asset(s) "
                "currently have elevated predictive/registry maintenance risk."
            )
        if water_elevated:
            bullets.append(
                f"Water shows elevated maintenance risk on {water_elevated} asset(s)."
            )
        if gas_elevated:
            bullets.append(
                f"Gas shows elevated registry risk on {gas_elevated} asset(s)."
            )
        if communications_elevated:
            bullets.append(
                f"Communications shows elevated registry risk on "
                f"{communications_elevated} asset(s)."
            )
        if road_elevated:
            bullets.append(
                f"Road shows elevated registry risk on {road_elevated} asset(s)."
            )
        if buildings_elevated:
            bullets.append(
                f"Buildings shows elevated registry risk on {buildings_elevated} asset(s)."
            )
        if renewables_elevated:
            bullets.append(
                f"Renewables shows elevated registry risk on {renewables_elevated} asset(s)."
            )
        if airport_elevated:
            bullets.append(
                f"Airport shows elevated registry risk on {airport_elevated} asset(s)."
            )
        if rail_elevated:
            bullets.append(
                f"Rail shows elevated registry risk on {rail_elevated} asset(s)."
            )
        for label, posture in (
            ("Water", water_posture),
            ("Power", power_posture),
            ("Gas", gas_posture),
            ("Communications", communications_posture),
            ("Road", road_posture),
            ("Buildings", buildings_posture),
            ("Renewables", renewables_posture),
            ("Airport", airport_posture),
            ("Rail", rail_posture),
        ):
            if posture in {"AT RISK", "CRITICAL", "UNAVAILABLE"}:
                bullets.append(f"{label} operational posture is {posture}.")
        if critical_high_alerts:
            bullets.append(
                f"{critical_high_alerts} critical/high alert(s) are currently open."
            )
        if active_wos:
            bullets.append(f"{active_wos} work order(s) are active in the corridor.")
        if weather_posture in {"AT RISK", "CRITICAL"}:
            bullets.append(f"Weather context posture is {weather_posture}.")
        if env_posture in {"AT RISK", "CRITICAL"}:
            bullets.append(f"Environmental context posture is {env_posture}.")
        if overall == "HEALTHY" and not bullets:
            bullets.append(
                "Water, Power, Gas, Communications, Road, Buildings, Renewables, "
                "Airport, and Rail operational signals, weather, and environment are "
                "within healthy thresholds."
            )
        # Deduplicate while preserving order
        seen: set[str] = set()
        out: list[str] = []
        for b in bullets:
            if b not in seen:
                seen.add(b)
                out.append(b)
        return out
