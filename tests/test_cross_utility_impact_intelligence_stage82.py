"""Stage 8.2 — Cross-utility impact explanation / disclaimer consistency."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.db.seed import seed_all
from app.db.seed.dependencies_catalog import DEPENDENCY_ASSUMPTION_DISCLAIMER
from app.db.session import SessionLocal
from app.domain.models import Asset, WorkOrder
from app.main import app
from app.services.cross_utility_impact_service import CrossUtilityImpactService
from app.services.operational_intelligence_service import OperationalIntelligenceService
from app.services.recommendation_service import (
    RecommendationService,
    _infer_recommendation_source,
)
from app.services.resilience_diagnostic_service import ResilienceDiagnosticService


def _feeder_asset() -> SimpleNamespace:
    return SimpleNamespace(
        id="FDR-A-01",
        name="Feeder A",
        utility_kind="power",
        zone_id="zone-a",
        status="online",
        profile={"condition": "critical"},
    )


def _assessment_with_road() -> dict:
    return {
        "source_asset_id": "FDR-A-01",
        "source_asset_name": "Feeder A",
        "source_utility": "power",
        "source_zone": "zone-a",
        "trigger_condition": "critical",
        "affected_assets": [
            {
                "asset_id": "PMP-A-01",
                "asset_name": "Pump A",
                "utility": "water",
                "zone": "zone-a",
                "impact_kind": "direct",
                "depth": 1,
                "posture": "potentially_affected",
            },
            {
                "asset_id": "RD-A-01",
                "asset_name": "Road A",
                "utility": "road",
                "zone": "zone-a",
                "impact_kind": "direct",
                "depth": 1,
                "posture": "potentially_affected",
            },
        ],
        "affected_utilities": ["road", "water"],
        "affected_zones": ["zone-a"],
        "affected_asset_count": 2,
        "dependency_paths": [
            {
                "asset_id": "RD-A-01",
                "depth": 1,
                "impact_kind": "direct",
                "path_asset_ids": ["FDR-A-01", "RD-A-01"],
                "path_dependency_ids": ["DEP-POC-005"],
            }
        ],
        "explanation": "Potential impact on water and road dependents.",
        "notes": [
            "Impact uses explicit asset_dependencies edges only.",
            "Illustrative POC dependency assumptions — not verified physical electrical topology.",
        ],
        "assessment_kind": "explicit_dependency_impact",
    }


def test_cross_utility_draft_includes_source_affected_and_road_disclaimer() -> None:
    db = SessionLocal()
    try:
        svc = OperationalIntelligenceService(db)
        draft = svc._cross_utility_assessment_to_draft(
            asset=_feeder_asset(),
            assessment=_assessment_with_road(),
        )
        assert draft is not None
        assert draft.rule_code == "cross_utility_dependency_impact"
        assert draft.affected_asset == "FDR-A-01"
        assert _infer_recommendation_source(draft.rule_code) == "cross_utility"

        assert "Observed source condition" in draft.description
        assert "Potential dependent impact" in draft.description
        assert "not declared failed" in draft.description.lower()
        assert "RD-A-01" in draft.description
        assert "road" in draft.description.lower()
        assert "illustrative" in draft.description.lower()
        assert "dependent-only" in draft.description.lower()
        assert DEPENDENCY_ASSUMPTION_DISCLAIMER.split("—")[0].strip().lower() in (
            draft.description.lower()
        )

        ctx = draft.context or {}
        assert ctx.get("kind") == "cross_utility_dependency_impact"
        assert ctx.get("observed_source_condition") == "critical"
        assert ctx.get("potential_dependent_impact") is True
        assert ctx.get("illustrative_poc") is True
        assert ctx.get("road_dependent_only") is True
        note = str(ctx.get("assumption_note") or "").lower()
        assert "illustrative" in note
        assert "not verified" in note
        assert "dependent-only" in note
        impact = ctx.get("impact") or {}
        assert "road" in [str(u).lower() for u in (impact.get("affected_utilities") or [])]
        assert "RD-A-01" in {
            str(a.get("asset_id")) for a in (impact.get("affected_assets") or [])
        }
        assert "zone-a" in (impact.get("affected_zones") or [])
        assert impact.get("hypothetical") is True
        assert any("illustrative" in str(n).lower() for n in (impact.get("notes") or []))
    finally:
        db.close()


def test_power_and_cross_utility_sources_remain_distinct() -> None:
    assert _infer_recommendation_source("power_critical_condition") == "telemetry"
    assert _infer_recommendation_source("cross_utility_dependency_impact") == "cross_utility"
    assert _infer_recommendation_source("road_congestion_elevated") == "telemetry"


def test_road_critical_has_no_outgoing_dependents() -> None:
    seed_all()
    db = SessionLocal()
    try:
        impact = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="RD-A-01",
            condition="critical",
        )
        assert impact["affected_asset_count"] == 0
        assert impact["affected_utilities"] == []
        assert any("illustrative" in n.lower() for n in impact.get("notes") or [])
    finally:
        db.close()


def test_power_critical_impact_includes_road_and_notes() -> None:
    seed_all()
    db = SessionLocal()
    try:
        impact = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="FDR-A-01",
            condition="critical",
        )
        utils = {str(u).lower() for u in impact.get("affected_utilities") or []}
        ids = {a["asset_id"] for a in impact.get("affected_assets") or []}
        assert "road" in utils
        assert "RD-A-01" in ids
        assert impact.get("mutates_operational_state") is False
        assert any("illustrative" in n.lower() for n in impact.get("notes") or [])
        assert any("potentially affected" in n.lower() for n in impact.get("notes") or [])
    finally:
        db.close()


def test_impact_api_exposes_notes_for_gis() -> None:
    seed_all()
    client = TestClient(app)
    res = client.post(
        "/api/impact/asset",
        json={"asset_id": "FDR-A-01", "condition": "critical"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert isinstance(body.get("notes"), list)
    assert body["notes"]
    assert any("illustrative" in n.lower() for n in body["notes"])
    assert body.get("mutates_operational_state") is False


def test_resilience_dependency_remains_evidence_only() -> None:
    seed_all()
    db = SessionLocal()
    try:
        # Ensure a critical feeder so dependency slice is more likely present.
        asset = db.get(Asset, "FDR-C-01")
        if asset is not None:
            profile = dict(asset.profile or {})
            profile["condition"] = "critical"
            asset.profile = profile
            db.commit()
        diag = ResilienceDiagnosticService(db).get_diagnostic(hours=24)
        dep = next((s for s in diag.slices if s.id == "dependency_exposure"), None)
        if dep is not None:
            assert dep.metrics.get("contributes_to_overall_posture") is False
            assert dep.metrics.get("hypothetical") is True
            assert dep.metrics.get("illustrative_poc") is True
            evidence = " ".join(dep.evidence).lower()
            assert "illustrative" in evidence or "poc" in evidence
    finally:
        asset = db.get(Asset, "FDR-C-01")
        if asset is not None:
            profile = dict(asset.profile or {})
            profile["condition"] = "healthy"
            asset.profile = profile
            db.commit()
        db.close()


def test_oi_list_does_not_auto_create_work_orders_when_xu_present() -> None:
    seed_all()
    db = SessionLocal()
    try:
        before_wo = db.query(WorkOrder).count()
        asset = db.get(Asset, "FDR-A-01")
        assert asset is not None
        profile = dict(asset.profile or {})
        profile["condition"] = "critical"
        asset.profile = profile
        db.commit()
        RecommendationService(db).list_recommendations()
        assert db.query(WorkOrder).count() == before_wo
    finally:
        asset = db.get(Asset, "FDR-A-01")
        if asset is not None:
            profile = dict(asset.profile or {})
            profile["condition"] = "healthy"
            asset.profile = profile
            db.commit()
        db.close()
