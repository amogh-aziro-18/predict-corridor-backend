"""U1.11 — Buildings resilience diagnostic slice."""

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


def test_buildings_slice_present_from_live_corridor_dashboard() -> None:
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
        }.issubset(ids)

        buildings = next(s for s in diag.slices if s.id == "buildings")
        assert buildings.label == "Buildings"
        assert buildings.kind == "operational"
        assert buildings.posture in {
            "HEALTHY",
            "STABLE",
            "AT RISK",
            "CRITICAL",
            "UNAVAILABLE",
        }
        assert (buildings.metrics or {}).get("utility_kind") == "buildings"
        assert (buildings.metrics or {}).get("asset_count", 0) >= 1
        evidence = " ".join(buildings.evidence).lower()
        assert "dashboard/buildings" in evidence or "telemetry" in (
            buildings.summary or ""
        ).lower()
        assert "not ml" in evidence or "rule-based" in evidence or "not weather" in evidence

        # Zone rows include buildings postures.
        assert len(diag.zones) >= 4
        for z in diag.zones:
            assert "buildings" in z.utility_postures

        assert "Buildings" in diag.note or "buildings" in diag.note.lower()
        assert "do not mutate" in diag.note.lower()
        assert "power→buildings" in diag.note.lower() or "power → buildings" in diag.note.lower()
        assert diag.utilities_available + diag.utilities_unavailable == 9
    finally:
        db.close()


def test_buildings_unavailable_not_fabricated_healthy() -> None:
    seed_all()
    db = SessionLocal()
    try:
        unavailable = CorridorUtilityPostureOut(
            utility="buildings",
            available=False,
            posture="UNAVAILABLE",
            overall_health=None,
            overall_condition="unavailable",
            asset_count=16,
            critical_assets=0,
            active_alerts=0,
            api_status="insufficient_data",
        )

        original = DashboardService.corridor_dashboard

        def _corridor_with_unavailable_buildings(self):
            body = original(self)
            utilities = [
                u if u.utility != "buildings" else unavailable for u in body.utilities
            ]
            return body.model_copy(update={"utilities": utilities})

        with patch.object(
            DashboardService,
            "corridor_dashboard",
            _corridor_with_unavailable_buildings,
        ):
            diag = ResilienceDiagnosticService(db).get_diagnostic(hours=24)

        buildings = next(s for s in diag.slices if s.id == "buildings")
        assert buildings.posture == "UNAVAILABLE"
        assert (buildings.metrics or {}).get("available") is False
        assert (buildings.metrics or {}).get("health") is None
        assert "unavailable" in (buildings.summary or "").lower() or "insufficient" in (
            buildings.summary or ""
        ).lower()
        assert buildings.posture != "HEALTHY"
    finally:
        db.close()


def test_dependency_exposure_can_include_buildings() -> None:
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
        buildings_targets = {"HVAC-A-01", "HVAC-C-01"}
        assert affected & buildings_targets, f"expected Power→Buildings target in {affected}"
        assert "buildings" in utils
        evidence_text = " ".join(dep.evidence).lower()
        assert "illustrative" in evidence_text or "poc" in evidence_text
        assert "buildings" in evidence_text or "dependent-only" in evidence_text
    finally:
        _set_condition(db, "FDR-C-01", "healthy")
        db.close()


def test_resilience_diagnostic_api_includes_buildings_slice() -> None:
    seed_all()
    client = _client()
    res = client.get("/api/resilience/diagnostic", params={"hours": 24})
    assert res.status_code == 200, res.text
    body = res.json()
    ids = {s["id"] for s in body["slices"]}
    assert "buildings" in ids
    assert {"water", "power", "gas", "communications", "road"}.issubset(ids)
    buildings = next(s for s in body["slices"] if s["id"] == "buildings")
    assert buildings["metrics"].get("utility_kind") == "buildings"
    assert body["overall_posture"] in {
        "HEALTHY",
        "STABLE",
        "AT RISK",
        "CRITICAL",
        "UNAVAILABLE",
    }
    zones = body.get("zones") or []
    assert len(zones) >= 4
    assert all("buildings" in (z.get("utility_postures") or {}) for z in zones)
