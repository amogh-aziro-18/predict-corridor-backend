"""Stage 7.2 — Road resilience diagnostic slice."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.schemas.dashboard import CorridorUtilityPostureOut
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Asset
from app.main import app
from app.services.dashboard_service import DashboardService
from app.services.resilience_diagnostic_service import ResilienceDiagnosticService


def _client() -> TestClient:
    return TestClient(app)


def _set_condition(db, asset_id: str, condition: str) -> None:
    asset = db.get(Asset, asset_id)
    assert asset is not None
    profile = dict(asset.profile or {})
    profile["condition"] = condition
    asset.profile = profile
    db.commit()


def test_road_slice_present_from_live_corridor_dashboard() -> None:
    seed_all()
    db = SessionLocal()
    try:
        diag = ResilienceDiagnosticService(db).get_diagnostic(hours=24)
        ids = {s.id for s in diag.slices}
        assert {"water", "power", "gas", "communications", "road"}.issubset(ids)

        road = next(s for s in diag.slices if s.id == "road")
        assert road.label == "Road"
        assert road.kind == "operational"
        assert road.posture in {
            "HEALTHY",
            "STABLE",
            "AT RISK",
            "CRITICAL",
            "UNAVAILABLE",
        }
        assert (road.metrics or {}).get("utility_kind") == "road"
        assert (road.metrics or {}).get("asset_count", 0) >= 1
        assert "dashboard/road" in " ".join(road.evidence).lower() or "telemetry" in (
            road.summary or ""
        ).lower()

        # Existing utility slices remain.
        for uid in ("water", "power", "gas", "communications"):
            slice_ = next(s for s in diag.slices if s.id == uid)
            assert slice_.kind == "operational"

        # Environment / weather remain separate context slices.
        assert "environment" in ids
        assert "weather" in ids
        env = next(s for s in diag.slices if s.id == "environment")
        weather = next(s for s in diag.slices if s.id == "weather")
        assert env.kind == "environmental"
        assert weather.kind == "weather"
        assert "Road" in diag.note or "road" in diag.note.lower()
        assert "do not mutate" in diag.note.lower() or "weather" in diag.note.lower()
    finally:
        db.close()


def test_road_unavailable_not_fabricated_healthy() -> None:
    """Insufficient/unavailable Road must not become HEALTHY or zero-fabricated."""
    seed_all()
    db = SessionLocal()
    try:
        unavailable = CorridorUtilityPostureOut(
            utility="road",
            available=False,
            posture="UNAVAILABLE",
            overall_health=None,
            overall_condition="unavailable",
            asset_count=8,
            critical_assets=0,
            active_alerts=0,
            api_status="insufficient_data",
        )

        original = DashboardService.corridor_dashboard

        def _corridor_with_unavailable_road(self):
            body = original(self)
            utilities = [
                u if u.utility != "road" else unavailable for u in body.utilities
            ]
            return body.model_copy(update={"utilities": utilities})

        with patch.object(
            DashboardService, "corridor_dashboard", _corridor_with_unavailable_road
        ):
            diag = ResilienceDiagnosticService(db).get_diagnostic(hours=24)

        road = next(s for s in diag.slices if s.id == "road")
        assert road.posture == "UNAVAILABLE"
        assert (road.metrics or {}).get("available") is False
        assert (road.metrics or {}).get("health") is None
        assert "unavailable" in (road.summary or "").lower() or "insufficient" in (
            road.summary or ""
        ).lower()
        assert road.posture != "HEALTHY"
    finally:
        db.close()


def test_dependency_exposure_includes_road_and_illustrative_disclaimer() -> None:
    """
    Diagnostic composes corridor dashboards first (may refresh live Power
    conditions). Assert Road can appear among dependent targets and that the
    illustrative POC disclaimer is always preserved — do not treat exposure as
    verified topology.
    """
    seed_all()
    db = SessionLocal()
    try:
        # Prefer a feeder that commonly stays critical under live telemetry refresh.
        _set_condition(db, "FDR-C-01", "critical")
        diag = ResilienceDiagnosticService(db).get_diagnostic(hours=24)
        ids = {s.id for s in diag.slices}
        assert "dependency_exposure" in ids
        dep = next(s for s in diag.slices if s.id == "dependency_exposure")
        assert dep.metrics.get("hypothetical") is True
        assert dep.metrics.get("illustrative_poc") is True
        note = str(dep.metrics.get("assumption_note") or "")
        assert "not verified" in note.lower() or "illustrative" in note.lower()
        affected = set(dep.metrics.get("affected_asset_ids") or [])
        utils = {str(u).lower() for u in (dep.metrics.get("affected_utilities") or [])}
        road_targets = {"RD-A-01", "RD-C-01"}
        assert affected & road_targets, f"expected a Power→Road target in {affected}"
        assert "road" in utils
        evidence_text = " ".join(dep.evidence).lower()
        assert "illustrative" in evidence_text or "poc" in evidence_text
        assert "dependent-only" in evidence_text or "power → road" in evidence_text
        # Does not elevate overall via dependency posture (still informational STABLE).
        assert dep.posture == "STABLE"
        assert dep.metrics.get("contributes_to_overall_posture") is False
    finally:
        _set_condition(db, "FDR-C-01", "healthy")
        db.close()


def test_resilience_diagnostic_api_includes_road_slice() -> None:
    seed_all()
    client = _client()
    res = client.get("/api/resilience/diagnostic", params={"hours": 24})
    assert res.status_code == 200, res.text
    body = res.json()
    ids = {s["id"] for s in body["slices"]}
    assert "road" in ids
    assert {"water", "power", "gas", "communications"}.issubset(ids)
    road = next(s for s in body["slices"] if s["id"] == "road")
    assert road["metrics"].get("utility_kind") == "road"
    assert body["overall_posture"] in {
        "HEALTHY",
        "STABLE",
        "AT RISK",
        "CRITICAL",
        "UNAVAILABLE",
    }


def test_existing_utility_slices_unchanged_shape() -> None:
    seed_all()
    db = SessionLocal()
    try:
        diag = ResilienceDiagnosticService(db).get_diagnostic(hours=24)
        for uid, label in (
            ("water", "Water"),
            ("power", "Power"),
            ("gas", "Gas"),
            ("communications", "Communications"),
        ):
            s = next(x for x in diag.slices if x.id == uid)
            assert s.label == label
            assert s.kind == "operational"
            assert "health" in (s.metrics or {})
            assert "asset_count" in (s.metrics or {})
    finally:
        db.close()
