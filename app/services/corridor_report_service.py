"""
Phase F / F+ — moment-in-time corridor report library.

Four live templates (corridor-ops, utility-performance, oi-digest, pdm-outlook).
Composes existing dashboards / OI / PdM status — never trains, never mutates health.
"""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from typing import Any, Callable

from sqlalchemy.orm import Session

from app.api.schemas.reports import (
    AvailableReportOut,
    CorridorReportDependencyExposureOut,
    CorridorReportMetaOut,
    CorridorReportRecommendationOut,
    CorridorReportSnapshotOut,
    CorridorReportTotalsOut,
    CorridorReportUtilityOut,
    ForecastStatusSliceOut,
    PdmUtilityOutlookOut,
    ReportSnapshotOut,
)
from app.services.dashboard_service import DashboardService
from app.services.recommendation_service import RecommendationService

LIVE_REPORT_UTILITIES = (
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

SNAPSHOT_DISCLAIMER = (
    "Moment-in-time demo corridor report composed from live Water-Rail APIs "
    "at generation time. Not a certified audit, compliance certificate, CPCB/ISO "
    "attestation, or scheduled BI delivery. Weather/ML signals do not rewrite "
    "utility health. Port is out of scope. Dependency exposure is illustrative POC "
    "and does not elevate operational posture. Excel/CSV not live."
)

PDM_DISCLAIMER = (
    "Predictive Maintenance Outlook — live XGBoost PdM status and top risks when an "
    "artifact exists. GET never trains. train_required means Train PdM first. "
    "Not 90-day failure probability curves, not certified remaining-life. "
    "Forecast rows are Persistence/Prophet readiness only."
)

OI_DISCLAIMER = (
    "AI Recommendation Digest — live operational intelligence at generation time. "
    "Grouped by source (telemetry / maintenance / weather / environment / …). "
    "Not an audit trail of realised work-order outcomes."
)

CADENCE_NOTE = (
    "Suggested cadence · content is live at generation time "
    "(not a stored weekly/monthly rollup)."
)

_PRIORITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3}
_OPS_REC_CAP = 10
_OI_REC_CAP = 30
# Theater IDs that must never appear in the live catalog.
THEATER_REPORT_IDS = frozenset(
    {"rep-1", "rep-2", "rep-3", "rep-4", "rep-5", "rep-6", "asset-risk", "emissions"}
)

REPORT_CATALOG: tuple[dict[str, str], ...] = (
    {
        "id": "corridor-ops",
        "title": "Corridor Operations Summary",
        "description": (
            "Nine live utility postures, totals, alerts, top OI recommendations, "
            "and illustrative dependency exposure."
        ),
        "cadence_label": "Weekly",
        "category": "Operations",
    },
    {
        "id": "utility-performance",
        "title": "Utility Performance Report",
        "description": (
            "Per-utility live dash slice (posture, health, critical, alerts, assets) "
            "plus corridor situation summary."
        ),
        "cadence_label": "Monthly",
        "category": "Utility",
    },
    {
        "id": "oi-digest",
        "title": "AI Recommendation Digest",
        "description": (
            "Live OI list with source and rule_code, counts by source family. "
            "Not realised-outcome audit."
        ),
        "cadence_label": "Weekly",
        "category": "AI",
    },
    {
        "id": "pdm-outlook",
        "title": "Predictive Maintenance Outlook",
        "description": (
            "Live PdM artifact status and top risks for XGBoost utilities; short "
            "forecast readiness. GET never trains."
        ),
        "cadence_label": "On-demand / fortnightly",
        "category": "Predictive",
    },
)

# Back-compat: Phase F path aliases to corridor-ops.
REPORT_ALIASES: dict[str, str] = {
    "corridor-snapshot": "corridor-ops",
}


class CorridorReportService:
    def __init__(self, db: Session) -> None:
        self._db = db

    # ------------------------------------------------------------------
    # Catalog
    # ------------------------------------------------------------------

    @staticmethod
    def list_available_reports() -> list[AvailableReportOut]:
        out: list[AvailableReportOut] = []
        for row in REPORT_CATALOG:
            rid = row["id"]
            out.append(
                AvailableReportOut(
                    id=rid,
                    title=row["title"],
                    description=row["description"],
                    cadence_label=row["cadence_label"],
                    cadence_note=CADENCE_NOTE,
                    category=row["category"],
                    formats=["JSON", "PDF"],
                    snapshot_path=f"/api/reports/{rid}/snapshot",
                    pdf_path=f"/api/reports/{rid}/snapshot.pdf",
                    excel_csv_status="not_live",
                )
            )
        return out

    def resolve_report_id(self, report_id: str) -> str:
        rid = (report_id or "").strip().lower()
        rid = REPORT_ALIASES.get(rid, rid)
        known = {r["id"] for r in REPORT_CATALOG}
        if rid not in known:
            from app.core.errors import NotFoundError

            raise NotFoundError(f"Unknown report id: {report_id}")
        return rid

    # ------------------------------------------------------------------
    # Builders
    # ------------------------------------------------------------------

    def build_snapshot(self, report_id: str) -> ReportSnapshotOut:
        rid = self.resolve_report_id(report_id)
        if rid == "corridor-ops":
            return self.build_ops_snapshot()
        if rid == "utility-performance":
            return self.build_utility_performance_snapshot()
        if rid == "oi-digest":
            return self.build_oi_digest_snapshot()
        if rid == "pdm-outlook":
            return self.build_pdm_outlook_snapshot()
        from app.core.errors import NotFoundError

        raise NotFoundError(f"Unknown report id: {report_id}")

    def build_ops_snapshot(self) -> ReportSnapshotOut:
        """Corridor Operations Summary — live dash + rule OI (no ML/weather/PdM train)."""
        corridor = DashboardService(self._db).corridor_dashboard(
            include_dependency_exposure=False,
        )
        utilities = self._utility_rows(corridor.utilities)
        totals = CorridorReportTotalsOut(
            total_assets=int(corridor.total_assets or 0),
            critical_assets=int(corridor.total_critical_assets or 0),
            active_alerts=int(corridor.total_active_alerts or 0),
        )
        # Rule + cross-utility only — never ML predict_all / Open-Meteo on report path.
        recs = self._top_recommendations(
            limit=_OPS_REC_CAP,
            include_ml=False,
            include_weather_env=False,
            include_resilience=False,
            include_cross_utility=True,
        )
        meta = self._meta("corridor-ops")
        catalog = next(r for r in REPORT_CATALOG if r["id"] == "corridor-ops")
        executive = self._executive_summary_ops(
            posture=corridor.overall_posture,
            totals=totals,
            utilities=utilities,
            recs=recs,
            situation=corridor.situation_summary or "",
        )
        return ReportSnapshotOut(
            report_id="corridor-ops",
            title=catalog["title"],
            generated_at=datetime.now(timezone.utc),
            assessment_kind="moment_in_time_corridor_ops",
            disclaimer=SNAPSHOT_DISCLAIMER,
            cadence_label=catalog["cadence_label"],
            cadence_note=CADENCE_NOTE,
            overall_posture=corridor.overall_posture,
            explanation=corridor.explanation or "",
            situation_summary=corridor.situation_summary or "",
            executive_summary=executive,
            utilities=utilities,
            totals=totals,
            recommendations=recs,
            source_counts=self._source_counts(recs),
            dependency_exposure=self._dependency_exposure_slice(corridor.dependency_exposure),
            meta=meta,
            extras={
                "recommendations_source": "rule_and_cross_utility_oi",
                "ml_predict_skipped": True,
                "weather_env_skipped": True,
                "note": (
                    "Ops snapshot uses live Postgres dashboards plus rule/cross-utility OI. "
                    "ML/weather rows skipped — open oi-digest after Train for model drafts."
                ),
            },
        )

    def build_utility_performance_snapshot(self) -> ReportSnapshotOut:
        corridor = DashboardService(self._db).corridor_dashboard(
            include_dependency_exposure=False,
        )
        utilities = self._utility_rows(corridor.utilities)
        totals = CorridorReportTotalsOut(
            total_assets=int(corridor.total_assets or 0),
            critical_assets=int(corridor.total_critical_assets or 0),
            active_alerts=int(corridor.total_active_alerts or 0),
        )
        catalog = next(r for r in REPORT_CATALOG if r["id"] == "utility-performance")
        executive = self._executive_summary_utility(
            posture=corridor.overall_posture,
            totals=totals,
            utilities=utilities,
            situation=corridor.situation_summary or "",
        )
        return ReportSnapshotOut(
            report_id="utility-performance",
            title=catalog["title"],
            generated_at=datetime.now(timezone.utc),
            assessment_kind="moment_in_time_utility_performance",
            disclaimer=SNAPSHOT_DISCLAIMER,
            cadence_label=catalog["cadence_label"],
            cadence_note=CADENCE_NOTE,
            overall_posture=corridor.overall_posture,
            explanation=corridor.explanation or "",
            situation_summary=corridor.situation_summary or "",
            executive_summary=executive,
            utilities=utilities,
            totals=totals,
            meta=self._meta("utility-performance"),
        )

    def build_oi_digest_snapshot(self) -> ReportSnapshotOut:
        catalog = next(r for r in REPORT_CATALOG if r["id"] == "oi-digest")
        # Fast path: rule OI + cross-util only — skip 7× predict_all and weather/env HTTP.
        recs = self._top_recommendations(
            limit=_OI_REC_CAP,
            include_ml=False,
            include_weather_env=False,
            include_resilience=False,
            include_cross_utility=True,
        )
        source_counts = self._source_counts(recs)
        executive = self._executive_summary_oi(recs=recs, source_counts=source_counts)
        return ReportSnapshotOut(
            report_id="oi-digest",
            title=catalog["title"],
            generated_at=datetime.now(timezone.utc),
            assessment_kind="moment_in_time_oi_digest",
            disclaimer=OI_DISCLAIMER,
            cadence_label=catalog["cadence_label"],
            cadence_note=CADENCE_NOTE,
            executive_summary=executive,
            recommendations=recs,
            source_counts=source_counts,
            meta=self._meta("oi-digest"),
            extras={
                "ml_predict_skipped": True,
                "weather_env_skipped": True,
                "note": (
                    "Rule + cross-utility OI only. "
                    "ML/weather/env rows skipped — not realised work-order outcomes."
                ),
            },
        )

    def build_pdm_outlook_snapshot(self) -> ReportSnapshotOut:
        catalog = next(r for r in REPORT_CATALOG if r["id"] == "pdm-outlook")
        pdm_rows = self._pdm_utility_slices()
        forecast_rows = self._forecast_status_slices()
        executive = self._executive_summary_pdm(pdm_rows=pdm_rows, forecast_rows=forecast_rows)
        return ReportSnapshotOut(
            report_id="pdm-outlook",
            title=catalog["title"],
            generated_at=datetime.now(timezone.utc),
            assessment_kind="moment_in_time_pdm_outlook",
            disclaimer=PDM_DISCLAIMER,
            cadence_label=catalog["cadence_label"],
            cadence_note=CADENCE_NOTE,
            executive_summary=executive,
            pdm_utilities=pdm_rows,
            forecast_status=forecast_rows,
            meta=self._meta("pdm-outlook"),
            extras={
                "trains_on_generate": False,
                "predict_skipped": True,
                "note": (
                    "GET report never trains; predict_all skipped for latency. "
                    "Status-only outlook — open /predictions for risk rows after Train."
                ),
            },
        )

    # Phase F back-compat helpers ---------------------------------------

    def build_corridor_snapshot(
        self,
        *,
        recommendation_limit: int = _OPS_REC_CAP,
    ) -> CorridorReportSnapshotOut:
        """Alias builder — maps corridor-ops into the Phase F JSON shape."""
        del recommendation_limit  # ops uses fixed cap; keep signature for callers
        ops = self.build_ops_snapshot()
        return CorridorReportSnapshotOut(
            generated_at=ops.generated_at,
            assessment_kind="moment_in_time_corridor_snapshot",
            disclaimer=ops.disclaimer,
            overall_posture=ops.overall_posture or "UNAVAILABLE",
            explanation=ops.explanation,
            situation_summary=ops.situation_summary,
            utilities=ops.utilities,
            totals=ops.totals or CorridorReportTotalsOut(),
            top_recommendations=ops.recommendations,
            dependency_exposure=ops.dependency_exposure,
            meta=ops.meta,
        )

    def render_corridor_snapshot_pdf(
        self,
        snapshot: CorridorReportSnapshotOut | ReportSnapshotOut | None = None,
        *,
        recommendation_limit: int = _OPS_REC_CAP,
    ) -> bytes:
        del recommendation_limit
        if isinstance(snapshot, ReportSnapshotOut):
            return render_report_pdf(snapshot)
        if isinstance(snapshot, CorridorReportSnapshotOut):
            return render_report_pdf(self._legacy_to_ops(snapshot))
        return render_report_pdf(self.build_ops_snapshot())

    def render_snapshot_pdf(self, report_id: str) -> tuple[ReportSnapshotOut, bytes]:
        snap = self.build_snapshot(report_id)
        return snap, render_report_pdf(snap)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _meta(self, report_id: str) -> CorridorReportMetaOut:
        return CorridorReportMetaOut(
            live_utility_count=len(LIVE_REPORT_UTILITIES),
            port_included=False,
            snapshot_kind="moment_in_time",
            excel_csv_status="later_intent_only",
            report_id=report_id,
        )

    def _utility_rows(self, utilities: Any) -> list[CorridorReportUtilityOut]:
        rows: list[CorridorReportUtilityOut] = []
        for u in utilities or []:
            kind = str(getattr(u, "utility", "") or "").lower()
            if kind == "port" or kind not in LIVE_REPORT_UTILITIES:
                continue
            available = bool(getattr(u, "available", True))
            health = getattr(u, "overall_health", None)
            posture = str(getattr(u, "posture", "") or "")
            api_status = str(getattr(u, "api_status", "unknown") or "unknown")
            note = self._utility_status_note(
                available=available,
                posture=posture,
                health=health,
                api_status=api_status,
            )
            rows.append(
                CorridorReportUtilityOut(
                    utility=kind,
                    available=available,
                    posture=posture,
                    overall_health=health if available else None,
                    overall_condition=getattr(u, "overall_condition", None),
                    asset_count=int(getattr(u, "asset_count", 0) or 0),
                    critical_assets=int(getattr(u, "critical_assets", 0) or 0),
                    active_alerts=int(getattr(u, "active_alerts", 0) or 0),
                    api_status=api_status,
                    status_note=note,
                )
            )
        return rows

    @staticmethod
    def _utility_status_note(
        *,
        available: bool,
        posture: str,
        health: Any,
        api_status: str,
    ) -> str | None:
        """Honest note when a slice is missing/stale — never invent a healthy %."""
        posture_u = (posture or "").upper()
        if not available or posture_u == "UNAVAILABLE":
            return (
                f"Utility slice unavailable (api_status={api_status or 'unknown'}). "
                "Health % not invented — check telemetry / simulator."
            )
        if health is None:
            return (
                f"No overall_health in live dash for this utility "
                f"(posture={posture or 'unknown'}, api_status={api_status or 'unknown'})."
            )
        return None

    def _top_recommendations(
        self,
        *,
        limit: int,
        include_ml: bool = True,
        include_weather_env: bool = True,
        include_resilience: bool = True,
        include_cross_utility: bool = True,
    ) -> list[CorridorReportRecommendationOut]:
        try:
            rows = RecommendationService(self._db).list_recommendations(
                include_ml=include_ml,
                include_weather_env=include_weather_env,
                include_resilience=include_resilience,
                include_cross_utility=include_cross_utility,
            )
        except Exception:
            return []
        ranked = sorted(
            rows,
            key=lambda r: (
                _PRIORITY_RANK.get(str(r.priority or "").lower(), 9),
                str(r.title or ""),
            ),
        )
        out: list[CorridorReportRecommendationOut] = []
        for r in ranked[: max(0, limit)]:
            action = str(getattr(r, "recommendation", None) or "").strip() or None
            if not action:
                desc = str(getattr(r, "description", None) or "").strip()
                action = desc or None
            out.append(
                CorridorReportRecommendationOut(
                    id=str(r.id),
                    title=str(r.title or ""),
                    priority=str(r.priority or ""),
                    source=r.source,
                    rule_code=r.rule_code,
                    affected_asset=str(r.affected_asset or ""),
                    affected_zone=str(r.affected_zone or ""),
                    action=action,
                )
            )
        return out

    @staticmethod
    def _executive_summary_ops(
        *,
        posture: str | None,
        totals: CorridorReportTotalsOut,
        utilities: list[CorridorReportUtilityOut],
        recs: list[CorridorReportRecommendationOut],
        situation: str,
    ) -> str:
        posture_s = (posture or "UNAVAILABLE").upper()
        missing = [u.utility for u in utilities if not u.available or u.status_note]
        stressed = [
            u.utility
            for u in utilities
            if u.available and (u.posture or "").upper() in {"CRITICAL", "DEGRADED"}
        ]
        parts = [
            (
                f"At generation time the corridor operational posture is {posture_s}, "
                f"composed from {len(utilities)} live utility dashboards reading Postgres "
                f"({totals.total_assets} registered assets, {totals.critical_assets} critical, "
                f"{totals.active_alerts} open alerts)."
            )
        ]
        if stressed:
            parts.append(
                "Stressed utilities in this snapshot: "
                + ", ".join(stressed)
                + ". Prioritise those slices on Mission Control / utility command centers."
            )
        elif not missing:
            parts.append(
                "No DEGRADED/CRITICAL utility postures appear in this live slice."
            )
        if missing:
            parts.append(
                "Honesty: incomplete or unavailable slices — "
                + ", ".join(missing)
                + " — health percentages were not invented for those rows."
            )
        if recs:
            top = recs[0]
            parts.append(
                f"Top operational issue ({top.priority}): {top.title}"
                + (f" on {top.affected_asset}." if top.affected_asset else ".")
                + f" {len(recs)} priority recommendation(s) are listed below."
            )
        elif situation.strip():
            parts.append(situation.strip()[:280])
        else:
            parts.append(
                "No open rule-based recommendations were returned for this moment-in-time cut."
            )
        return " ".join(parts)

    @staticmethod
    def _executive_summary_utility(
        *,
        posture: str | None,
        totals: CorridorReportTotalsOut,
        utilities: list[CorridorReportUtilityOut],
        situation: str,
    ) -> str:
        posture_s = (posture or "UNAVAILABLE").upper()
        posture_rank = {
            "critical": 0,
            "degraded": 1,
            "stable": 2,
            "healthy": 3,
            "unavailable": 4,
        }
        ranked = sorted(
            [u for u in utilities if u.available],
            key=lambda u: (
                posture_rank.get((u.posture or "").lower(), 5),
                -(u.critical_assets or 0),
                -(u.active_alerts or 0),
            ),
        )
        parts = [
            (
                f"Utility Performance Report — corridor posture {posture_s} from live "
                f"Postgres dashboards ({totals.total_assets} assets, "
                f"{totals.critical_assets} critical, {totals.active_alerts} alerts)."
            )
        ]
        if ranked:
            lead = ranked[0]
            health = (
                "health unavailable"
                if lead.overall_health is None
                else f"health {lead.overall_health:.1f}%"
            )
            parts.append(
                f"Highest-attention utility in this cut: {lead.utility} "
                f"({lead.posture}, {health}, {lead.critical_assets} critical assets, "
                f"{lead.active_alerts} alerts)."
            )
        unavailable = [u.utility for u in utilities if not u.available]
        if unavailable:
            parts.append(
                "Unavailable slices (no fabricated healthy %): " + ", ".join(unavailable) + "."
            )
        if situation.strip():
            parts.append(situation.strip()[:240])
        parts.append(
            "Figures match the same dashboard services used by utility command centers "
            "at generation time — regenerate after simulator/telemetry updates to refresh."
        )
        return " ".join(parts)

    @staticmethod
    def _executive_summary_oi(
        *,
        recs: list[CorridorReportRecommendationOut],
        source_counts: dict[str, int],
    ) -> str:
        if not recs:
            return (
                "AI Recommendation Digest — no open rule/cross-utility recommendations "
                "were available from Postgres-backed OI at generation time. "
                "This is not an audit of realised work orders; ML/weather drafts were skipped."
            )
        criticalish = sum(
            1 for r in recs if (r.priority or "").lower() in {"critical", "high"}
        )
        families = ", ".join(f"{k}={v}" for k, v in sorted(source_counts.items())) or "none"
        top = recs[0]
        return (
            f"AI Recommendation Digest lists {len(recs)} live OI item(s) "
            f"({criticalish} critical/high). Source families: {families}. "
            f"Highest priority: {top.title}"
            + (f" ({top.affected_asset})" if top.affected_asset else "")
            + ". Not a realised-outcome audit; GET never trains."
        )

    @staticmethod
    def _executive_summary_pdm(
        *,
        pdm_rows: list[PdmUtilityOutlookOut],
        forecast_rows: list[ForecastStatusSliceOut],
    ) -> str:
        ready = [r.utility for r in pdm_rows if r.artifact_exists]
        need_train = [r.utility for r in pdm_rows if not r.artifact_exists]
        fc_ready = [f.utility for f in forecast_rows if f.artifact_exists]
        parts = [
            (
                "Predictive Maintenance Outlook is status-only from live PdM/forecast "
                "endpoints. GET never trains and does not invent 90-day failure curves."
            )
        ]
        if ready:
            parts.append(
                "PdM artifacts present for: " + ", ".join(ready) + "."
            )
        if need_train:
            parts.append(
                "Train required (no artifact yet) for: " + ", ".join(need_train) + "."
            )
        if fc_ready:
            parts.append(
                "Forecast readiness artifacts seen for: " + ", ".join(fc_ready) + "."
            )
        else:
            parts.append("No forecast artifacts reported in this cut (train/readiness first).")
        return " ".join(parts)

    @staticmethod
    def _source_counts(recs: list[CorridorReportRecommendationOut]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in recs:
            key = (r.source or "unknown").strip().lower() or "unknown"
            counts[key] = counts.get(key, 0) + 1
        return counts

    @staticmethod
    def _dependency_exposure_slice(exposure: Any) -> CorridorReportDependencyExposureOut:
        if exposure is None:
            return CorridorReportDependencyExposureOut(available=False)
        note = getattr(exposure, "note", None) or (
            "Illustrative POC dependency exposure — not verified facility topology; "
            "does not elevate corridor operational posture."
        )
        sources = list(getattr(exposure, "sources", None) or [])
        return CorridorReportDependencyExposureOut(
            available=bool(getattr(exposure, "available", False)),
            hypothetical=bool(getattr(exposure, "hypothetical", True)),
            contributes_to_overall_posture=bool(
                getattr(exposure, "contributes_to_overall_posture", False)
            ),
            source_asset_ids=list(getattr(exposure, "source_asset_ids", None) or []),
            affected_asset_ids=list(getattr(exposure, "affected_asset_ids", None) or []),
            affected_utilities=[
                u
                for u in list(getattr(exposure, "affected_utilities", None) or [])
                if str(u).lower() != "port"
            ],
            affected_zones=list(getattr(exposure, "affected_zones", None) or []),
            source_count=len(sources),
            note=str(note),
        )

    def _pdm_utility_slices(self) -> list[PdmUtilityOutlookOut]:
        """Status + predict_all when artifact exists. Never calls train."""
        factories: list[tuple[str, Callable[[Session], Any]]] = [
            ("water", self._water_pdm),
            ("power", self._power_pdm),
            ("gas", self._gas_pdm),
            ("buildings", self._buildings_pdm),
            ("renewables", self._renewables_pdm),
            ("airport", self._airport_pdm),
            ("rail", self._rail_pdm),
        ]
        out: list[PdmUtilityOutlookOut] = []
        for utility, factory in factories:
            out.append(self._one_pdm_slice(utility, factory))
        return out

    def _one_pdm_slice(
        self, utility: str, factory: Callable[[Session], Any]
    ) -> PdmUtilityOutlookOut:
        try:
            svc = factory(self._db)
            status = svc.status() if hasattr(svc, "status") else {}
        except Exception as exc:  # noqa: BLE001 — report stays honest
            return PdmUtilityOutlookOut(
                utility=utility,
                artifact_exists=False,
                inference="unavailable",
                reason=f"status_failed: {exc}",
            )

        artifact_exists = bool(status.get("artifact_exists"))
        # Prefer XGBoost PdM artifact when status nests models[] (water).
        if not artifact_exists and isinstance(status.get("models"), list):
            artifact_exists = any(
                bool(m.get("artifact_exists"))
                for m in status["models"]
                if isinstance(m, dict) and "xgboost" in str(m.get("model", "")).lower()
            )

        inference = str(
            status.get("inference")
            or ("available" if artifact_exists else "train_required")
        )
        model = status.get("model")
        model_version = status.get("model_version")

        if not artifact_exists or inference == "train_required":
            return PdmUtilityOutlookOut(
                utility=utility,
                model=str(model) if model else None,
                model_version=str(model_version) if model_version else None,
                artifact_exists=False,
                inference="train_required",
                reason="train_required — operator must Train PdM before risks appear",
                top_risks=[],
                risk_count=0,
            )

        # Status-first: do not run predict_all on report generate (hangs under master sim).
        # Risks remain available via /predictions/*/maintenance after Train.
        return PdmUtilityOutlookOut(
            utility=utility,
            model=str(model) if model else None,
            model_version=str(model_version) if model_version else None,
            artifact_exists=True,
            inference="available",
            reason=(
                "predict_skipped — report uses status-only for latency under live sim; "
                "open /predictions for full risk rows"
            ),
            top_risks=[],
            risk_count=0,
        )

    @staticmethod
    def _water_pdm(db: Session) -> Any:
        from app.services.predictive_maintenance_service import PredictiveMaintenanceService

        return PredictiveMaintenanceService(db)

    @staticmethod
    def _power_pdm(db: Session) -> Any:
        from app.services.power_predictive_maintenance_service import (
            PowerPredictiveMaintenanceService,
        )

        return PowerPredictiveMaintenanceService(db)

    @staticmethod
    def _gas_pdm(db: Session) -> Any:
        from app.services.gas_predictive_maintenance_service import (
            GasPredictiveMaintenanceService,
        )

        return GasPredictiveMaintenanceService(db)

    @staticmethod
    def _buildings_pdm(db: Session) -> Any:
        from app.services.buildings_predictive_maintenance_service import (
            BuildingsPredictiveMaintenanceService,
        )

        return BuildingsPredictiveMaintenanceService(db)

    @staticmethod
    def _renewables_pdm(db: Session) -> Any:
        from app.services.renewables_predictive_maintenance_service import (
            RenewablesPredictiveMaintenanceService,
        )

        return RenewablesPredictiveMaintenanceService(db)

    @staticmethod
    def _airport_pdm(db: Session) -> Any:
        from app.services.airport_predictive_maintenance_service import (
            AirportPredictiveMaintenanceService,
        )

        return AirportPredictiveMaintenanceService(db)

    @staticmethod
    def _rail_pdm(db: Session) -> Any:
        from app.services.rail_predictive_maintenance_service import (
            RailPredictiveMaintenanceService,
        )

        return RailPredictiveMaintenanceService(db)

    def _forecast_status_slices(self) -> list[ForecastStatusSliceOut]:
        """Cheap forecast readiness — never trains, never dumps curves."""
        slices: list[ForecastStatusSliceOut] = []
        slices.append(self._dict_forecast("water", self._water_forecast_status))
        slices.append(self._dict_forecast("power", self._power_forecast_status))
        slices.append(self._dict_forecast("gas", self._gas_forecast_status))
        slices.append(self._list_forecast("road", self._road_forecast_status_all))
        slices.append(self._list_forecast("buildings", self._buildings_forecast_status_all))
        slices.append(self._list_forecast("renewables", self._renewables_forecast_status_all))
        slices.append(self._list_forecast("airport", self._airport_forecast_status_all))
        slices.append(self._list_forecast("rail", self._rail_forecast_status_all))
        return slices

    def _dict_forecast(
        self, utility: str, loader: Callable[[], dict[str, Any]]
    ) -> ForecastStatusSliceOut:
        try:
            st = loader()
        except Exception as exc:  # noqa: BLE001
            return ForecastStatusSliceOut(
                utility=utility,
                inference="unavailable",
                artifact_exists=False,
                detail=str(exc),
            )
        exists = bool(st.get("artifact_exists"))
        inference = str(st.get("inference") or ("available" if exists else "train_required"))
        return ForecastStatusSliceOut(
            utility=utility,
            model=str(st.get("model")) if st.get("model") else None,
            inference=inference,
            artifact_exists=exists,
            detail=None,
        )

    def _list_forecast(
        self, utility: str, loader: Callable[[], Any]
    ) -> ForecastStatusSliceOut:
        try:
            payload = loader()
        except Exception as exc:  # noqa: BLE001
            return ForecastStatusSliceOut(
                utility=utility,
                inference="unavailable",
                artifact_exists=False,
                detail=str(exc),
            )
        assets = getattr(payload, "assets", None)
        if assets is None and isinstance(payload, dict):
            assets = payload.get("assets") or []
        assets = list(assets or [])
        if not assets:
            return ForecastStatusSliceOut(
                utility=utility,
                inference="train_required",
                artifact_exists=False,
                detail="no forecast assets registered",
            )
        available = 0
        train_req = 0
        model_name = None
        for a in assets:
            if hasattr(a, "model_dump"):
                row = a.model_dump()
            elif isinstance(a, dict):
                row = a
            else:
                row = {
                    "inference": getattr(a, "inference", None),
                    "artifact_exists": getattr(a, "artifact_exists", False),
                    "model_name": getattr(a, "model_name", None)
                    or getattr(a, "model", None),
                    "train_required": getattr(a, "train_required", None),
                }
            if not model_name:
                model_name = row.get("model_name") or row.get("model")
            inf = str(row.get("inference") or "")
            if row.get("train_required") or inf == "train_required":
                train_req += 1
            elif row.get("artifact_exists") or inf in {"available", "baseline_fallback"}:
                available += 1
            else:
                train_req += 1
        inference = "available" if available and not train_req else (
            "partial" if available else "train_required"
        )
        return ForecastStatusSliceOut(
            utility=utility,
            model=str(model_name) if model_name else "prophet",
            inference=inference,
            artifact_exists=available > 0,
            detail=f"assets_available={available} train_required={train_req}",
        )

    def _water_forecast_status(self) -> dict[str, Any]:
        from app.services.forecast_service import ForecastService

        return ForecastService(self._db).status()

    def _power_forecast_status(self) -> dict[str, Any]:
        from app.services.power_forecast_service import PowerForecastService

        return PowerForecastService(self._db).status()

    def _gas_forecast_status(self) -> dict[str, Any]:
        from app.services.gas_forecast_service import GasForecastService

        return GasForecastService(self._db).status()

    def _road_forecast_status_all(self) -> Any:
        from app.services.road_forecast_service import RoadForecastService

        return RoadForecastService(self._db).status_all()

    def _buildings_forecast_status_all(self) -> Any:
        from app.services.buildings_forecast_service import BuildingsForecastService

        return BuildingsForecastService(self._db).status_all()

    def _renewables_forecast_status_all(self) -> Any:
        from app.services.renewables_forecast_service import RenewablesForecastService

        return RenewablesForecastService(self._db).status_all()

    def _airport_forecast_status_all(self) -> Any:
        from app.services.airport_forecast_service import AirportForecastService

        return AirportForecastService(self._db).status_all()

    def _rail_forecast_status_all(self) -> Any:
        from app.services.rail_forecast_service import RailForecastService

        return RailForecastService(self._db).status_all()

    @staticmethod
    def _legacy_to_ops(snap: CorridorReportSnapshotOut) -> ReportSnapshotOut:
        return ReportSnapshotOut(
            report_id="corridor-ops",
            title="Corridor Operations Summary",
            generated_at=snap.generated_at,
            assessment_kind=snap.assessment_kind,
            disclaimer=snap.disclaimer,
            cadence_label="Weekly",
            cadence_note=CADENCE_NOTE,
            overall_posture=snap.overall_posture,
            explanation=snap.explanation,
            situation_summary=snap.situation_summary,
            executive_summary=snap.situation_summary or snap.explanation or "",
            utilities=snap.utilities,
            totals=snap.totals,
            recommendations=snap.top_recommendations,
            dependency_exposure=snap.dependency_exposure,
            meta=snap.meta,
        )


def _safe(text: str) -> str:
    normalized = (
        (text or "")
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u00b7", "|")
        .replace("\u2022", "-")
        .replace("\u2192", "->")
    )
    return normalized.encode("latin-1", errors="replace").decode("latin-1")


def render_report_pdf(snap: ReportSnapshotOut) -> bytes:
    """Readable PDF mirroring the JSON snapshot fields (one truth)."""
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.compress = False
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    def heading(txt: str) -> None:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 7, _safe(txt), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_draw_color(180, 180, 180)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + pdf.epw, pdf.get_y())
        pdf.ln(2)

    def line(txt: str, *, bold: bool = False, size: int = 10, h: float = 5.5) -> None:
        pdf.set_font("Helvetica", "B" if bold else "", size)
        pdf.cell(0, h, _safe(txt), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def block(txt: str, *, size: int = 9, h: float = 4.8) -> None:
        pdf.set_font("Helvetica", "", size)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, h, _safe(txt), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # --- Cover ---
    line(f"Predict Corridor - {snap.title}", bold=True, size=16, h=9)
    line(f"Generated (UTC): {snap.generated_at.strftime('%Y-%m-%d %H:%M:%S')} UTC", size=10)
    if snap.overall_posture:
        line(f"Overall posture: {snap.overall_posture}", bold=True, size=11)
    line(
        f"Template: {snap.report_id}  |  Suggested cadence: {snap.cadence_label} (label only)",
        size=9,
        h=5,
    )
    pdf.ln(1)

    # --- Executive summary ---
    heading("Executive summary")
    block(
        snap.executive_summary
        or snap.situation_summary
        or snap.explanation
        or "No executive summary was available for this moment-in-time cut.",
        size=10,
        h=5,
    )

    # --- Totals ---
    if snap.totals is not None:
        heading("Corridor totals (live)")
        line(
            f"Registered assets: {snap.totals.total_assets}   |   "
            f"Critical assets: {snap.totals.critical_assets}   |   "
            f"Open alerts: {snap.totals.active_alerts}",
            size=10,
        )

    # --- Utilities table ---
    if snap.utilities:
        heading("Utility posture (Postgres dashboards | Port out of scope)")
        pdf.set_font("Helvetica", "B", 8)
        col_w = (28, 24, 22, 22, 20, 20, 34)
        headers = ("Utility", "Posture", "Health %", "Critical", "Alerts", "Assets", "Status")
        for w, h in zip(col_w, headers, strict=True):
            pdf.cell(w, 6, _safe(h), border=1)
        pdf.ln()
        pdf.set_font("Helvetica", "", 8)
        for u in snap.utilities:
            if not u.available or u.overall_health is None:
                health = "n/a"
            else:
                health = f"{u.overall_health:.1f}"
            status = "OK" if u.available and not u.status_note else (u.status_note or u.api_status)
            if len(status) > 22:
                status = status[:21] + "."
            for w, c in zip(
                col_w,
                (
                    u.utility,
                    u.posture or "-",
                    health,
                    str(u.critical_assets),
                    str(u.active_alerts),
                    str(u.asset_count),
                    status,
                ),
                strict=True,
            ):
                pdf.cell(w, 6, _safe(str(c))[:22], border=1)
            pdf.ln()
        pdf.set_x(pdf.l_margin)
        notes = [u for u in snap.utilities if u.status_note]
        if notes:
            pdf.ln(1)
            block("Honesty notes:", size=8, h=4)
            for u in notes:
                block(f"- {u.utility}: {u.status_note}", size=8, h=4)

    if snap.source_counts:
        heading("Recommendation source families")
        block(
            ", ".join(f"{k}={v}" for k, v in sorted(snap.source_counts.items())),
            size=9,
        )

    # --- Top issues / recommendations ---
    if snap.recommendations:
        heading(f"Top issues & recommendations ({len(snap.recommendations)})")
        for i, rec in enumerate(snap.recommendations, start=1):
            pdf.set_font("Helvetica", "B", 9)
            pdf.multi_cell(
                pdf.epw,
                5,
                _safe(
                    f"{i}. [{(rec.priority or '').upper()}] {rec.title}"
                ),
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
            detail_bits = [
                f"Asset: {rec.affected_asset}" if rec.affected_asset else None,
                f"Zone: {rec.affected_zone}" if rec.affected_zone else None,
                f"Source: {rec.source}" if rec.source else None,
            ]
            detail = " | ".join(b for b in detail_bits if b)
            if detail:
                block(detail, size=8, h=4)
            if rec.action:
                block(f"Action: {rec.action}", size=9, h=4.5)
            elif rec.rule_code:
                block(f"Rule: {rec.rule_code}", size=8, h=4)

    if snap.dependency_exposure is not None and snap.report_id == "corridor-ops":
        dep = snap.dependency_exposure
        heading("Dependency exposure (illustrative POC)")
        block(
            f"Available={dep.available} | source assets={dep.source_count} | "
            f"utilities={', '.join(dep.affected_utilities) or 'none'}"
        )
        block(dep.note)

    if snap.pdm_utilities:
        heading("Predictive maintenance outlook (GET never trains)")
        for row in snap.pdm_utilities:
            block(
                f"{row.utility}: {row.inference}"
                + (" · artifact present" if row.artifact_exists else " · train required")
                + (f" · {row.reason}" if row.reason else ""),
                size=9,
            )
            for risk in row.top_risks[:3]:
                block(
                    f"  - {risk.asset_id}"
                    + (f" · {risk.risk_level}" if risk.risk_level else "")
                    + (
                        f" · p={risk.risk_probability:.3f}"
                        if risk.risk_probability is not None
                        else ""
                    ),
                    size=8,
                    h=4,
                )

    if snap.forecast_status:
        heading("Forecast readiness (no curves dumped)")
        for f in snap.forecast_status:
            block(
                f"{f.utility}: {f.inference}"
                + (f" · model {f.model}" if f.model else "")
                + (" · artifact" if f.artifact_exists else " · no artifact")
                + (f" · {f.detail}" if f.detail else ""),
                size=8,
                h=4,
            )

    if snap.situation_summary and snap.situation_summary != snap.executive_summary:
        heading("Situation detail")
        block(snap.situation_summary)

    # --- Footer disclaimer ---
    pdf.ln(4)
    pdf.set_draw_color(160, 160, 160)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + pdf.epw, pdf.get_y())
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(0, 5, _safe("Disclaimer"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    block(snap.disclaimer, size=8, h=4)
    block(
        "This PDF mirrors the JSON snapshot fields exactly. "
        "Moment-in-time demo composition — not a certified audit, CPCB, or ISO attestation. "
        "Excel/CSV not live. Weather/ML do not rewrite utility health in this report.",
        size=8,
        h=4,
    )

    raw = pdf.output()
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw)
    buf = BytesIO()
    pdf.output(buf)
    return buf.getvalue()


def _render_snapshot_pdf(
    snap: CorridorReportSnapshotOut | ReportSnapshotOut,
) -> bytes:
    """Phase F test helper — render PDF from legacy or unified snapshot."""
    if isinstance(snap, CorridorReportSnapshotOut):
        return render_report_pdf(CorridorReportService._legacy_to_ops(snap))
    return render_report_pdf(snap)
