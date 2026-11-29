"""U4.11 — Rail resilience diagnostic slice."""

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


def test_rail_slice_present_from_live_corridor_dashboard() -> None:
    seed_all()
    db = SessionLocal()
    try:
        diag = ResilienceDiagnosticService(db).get_diagnostic(hours=24)
        ids = {s.id for s in diag.slices}
        assert {
            "water",
            "power",
            "gas",
            "communications",
            "road",
            "buildings",
            "renewables",
            "airport",
            "rail",
        }.issubset(ids)

        rail = next(s for s in diag.slices if s.id == "rail")
        assert rail.label == "Rail"
        assert rail.kind == "operational"
        assert rail.posture in {
            "HEALTHY",
            "STABLE",
            "AT RISK",
            "CRITICAL",
            "UNAVAILABLE",
        }
        assert (rail.metrics or {}).get("utility_kind") == "rail"
        assert (rail.metrics or {}).get("asset_count", 0) >= 1
        evidence = " ".join(rail.evidence).lower()
        assert "dashboard/rail" in evidence or "telemetry" in (
            rail.summary or ""
        ).lower()
        assert "not ml" in evidence or "rule-based" in evidence or "not weather" in evidence

        assert len(diag.zones) >= 4
        for z in diag.zones:
            assert "rail" in z.utility_postures

        assert "Rail" in diag.note or "rail" in diag.note.lower()
        assert "do not mutate" in diag.note.lower()
        note_l = diag.note.lower()
        assert "power→rail" in note_l or "power → rail" in note_l
        assert diag.utilities_available + diag.utilities_unavailable == 9
    finally:
        db.close()


def test_rail_unavailable_not_fabricated_healthy() -> None:
    seed_all()
    db = SessionLocal()
    try:
        unavailable = CorridorUtilityPostureOut(
            utility="rail",
            available=False,
            posture="UNAVAILABLE",
            overall_health=None,
            overall_condition="unavailable",
            asset_count=12,
            critical_assets=0,
            active_alerts=0,
            api_status="insufficient_data",
        )

        original = DashboardService.corridor_dashboard

        def _corridor_with_unavailable_rail(self):
            body = original(self)
            utilities = [
                u if u.utility != "rail" else unavailable for u in body.utilities
            ]
            return body.model_copy(update={"utilities": utilities})

        with patch.object(
            DashboardService,
            "corridor_dashboard",
            _corridor_with_unavailable_rail,
        ):
            diag = ResilienceDiagnosticService(db).get_diagnostic(hours=24)

        rail = next(s for s in diag.slices if s.id == "rail")
        assert rail.posture == "UNAVAILABLE"
        assert (rail.metrics or {}).get("available") is False
        assert (rail.metrics or {}).get("health") is None
        assert "unavailable" in (rail.summary or "").lower() or "insufficient" in (
            rail.summary or ""
        ).lower()
        assert rail.posture != "HEALTHY"
    finally:
        db.close()


def test_dependency_exposure_can_include_rail() -> None:
    seed_all()
    db = SessionLocal()
    try:
        _set_condition(db, "FDR-C-01", "critical")
        diag = ResilienceDiagnosticService(db).get_diagnostic(hours=24)
        assert "dependency_exposure" in {s.id for s in diag.slices}
        dep = next(s for s in diag.slices if s.id == "dependency_exposure")
        assert dep.metrics.get("hypothetical") is True
        assert dep.metrics.get("contributes_to_overall_posture") is False
        assert dep.posture == "STABLE"
        affected = set(dep.metrics.get("affected_asset_ids") or [])
        utils = {str(u).lower() for u in (dep.metrics.get("affected_utilities") or [])}
        assert (
            "TRAC-C-01" in affected or "SIG-C-01" in affected
        ), f"expected Power→Rail target in {affected}"
        assert "rail" in utils
        evidence_text = " ".join(dep.evidence).lower()
        assert "illustrative" in evidence_text or "poc" in evidence_text
        assert (
            "rail" in evidence_text
            or "dependent-only" in evidence_text
            or "power → rail" in evidence_text
            or "trac-c-01" in evidence_text
            or "sig-c-01" in evidence_text
        )
    finally:
        _set_condition(db, "FDR-C-01", "healthy")
        db.close()


def test_weather_env_slices_do_not_claim_rail_health_mutation() -> None:
    seed_all()
    db = SessionLocal()
    try:
        diag = ResilienceDiagnosticService(db).get_diagnostic(hours=24)
        weather = next(s for s in diag.slices if s.id == "weather")
        env = next(s for s in diag.slices if s.id == "environment")
        assert (weather.metrics or {}).get("mutates_utility_health") is False
        assert (env.metrics or {}).get("mutates_utility_health") is False
        evidence = " ".join(weather.evidence + env.evidence).lower()
        assert "do not mutate" in evidence or "does not mutate" in evidence
        assert "rail" in diag.note.lower()
        assert "not per-asset" in diag.note.lower() or "centroid" in diag.note.lower()
    finally:
        db.close()


def test_resilience_diagnostic_api_includes_rail_slice() -> None:
    seed_all()
    client = _client()
    res = client.get("/api/resilience/diagnostic", params={"hours": 24})
    assert res.status_code == 200, res.text
    body = res.json()
    ids = {s["id"] for s in body["slices"]}
    assert "rail" in ids
    assert {
        "water",
        "power",
        "gas",
        "communications",
        "road",
        "buildings",
        "renewables",
        "airport",
    }.issubset(ids)
    rail = next(s for s in body["slices"] if s["id"] == "rail")
    assert rail["metrics"].get("utility_kind") == "rail"
    assert body["overall_posture"] in {
        "HEALTHY",
        "STABLE",
        "AT RISK",
        "CRITICAL",
        "UNAVAILABLE",
    }
    zones = body.get("zones") or []
    assert len(zones) >= 4
    assert all("rail" in (z.get("utility_postures") or {}) for z in zones)
    assert body["utilities_available"] + body["utilities_unavailable"] == 9
