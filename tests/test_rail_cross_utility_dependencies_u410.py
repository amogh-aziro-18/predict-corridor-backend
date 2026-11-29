"""U4.10 — Power → Rail illustrative POC dependency edges (zones A + C · TRAC + SIG)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.schemas.telemetry import TelemetryEnvelope
from app.db.seed import seed_all
from app.db.seed.dependencies_catalog import (
    DEPENDENCY_EDGES,
    EXPECTED_DEPENDENCY_COUNT,
)
from app.db.session import SessionLocal
from app.domain.enums import DependencyType
from app.domain.models import Asset, AssetDependency, WorkOrder
from app.main import app
from app.services.cross_utility_impact_service import CrossUtilityImpactService
from app.services.recommendation_service import RecommendationService
from app.services.telemetry_service import TelemetryService
from app.utilities.rail.seed_catalog import RAIL_ASSET_IDS

_PRIOR_EDGE_IDS = {
    "DEP-POC-001",
    "DEP-POC-002",
    "DEP-POC-003",
    "DEP-POC-004",
    "DEP-POC-005",
    "DEP-POC-006",
    "DEP-POC-007",
    "DEP-POC-008",
    "DEP-POC-009",
    "DEP-POC-010",
    "DEP-POC-011",
    "DEP-POC-012",
    "DEP-POC-013",
    "DEP-POC-014",
}
_RAIL_EDGE_IDS = {
    "DEP-POC-015",
    "DEP-POC-016",
    "DEP-POC-017",
    "DEP-POC-018",
}


def test_catalog_adds_power_to_rail_edges() -> None:
    ids = {e["id"] for e in DEPENDENCY_EDGES}
    assert _PRIOR_EDGE_IDS.issubset(ids)
    assert _RAIL_EDGE_IDS.issubset(ids)
    assert EXPECTED_DEPENDENCY_COUNT == 18
    assert len(DEPENDENCY_EDGES) == 18

    rail_edges = [e for e in DEPENDENCY_EDGES if e["id"] in _RAIL_EDGE_IDS]
    assert len(rail_edges) == 4
    for edge in rail_edges:
        src = str(edge["source_asset_id"])
        assert src.startswith("FDR-")
        tgt = str(edge["target_asset_id"])
        assert tgt.startswith("TRAC-") or tgt.startswith("SIG-")
        assert edge["dependency_type"] == DependencyType.SUPPLIES.value
        assert edge["enabled"] is True
        note = str(edge.get("assumption_note") or "")
        assert "Illustrative POC" in note or "illustrative" in note.lower()
        assert "not verified" in note.lower()
        assert "Rail" in note or "rail" in note.lower()
        assert "dependent-only" in note.lower() or "dependent only" in note.lower()

    by_id = {e["id"]: e for e in DEPENDENCY_EDGES}
    assert by_id["DEP-POC-015"]["source_asset_id"] == "FDR-A-01"
    assert by_id["DEP-POC-015"]["target_asset_id"] == "TRAC-A-01"
    assert by_id["DEP-POC-016"]["source_asset_id"] == "FDR-C-01"
    assert by_id["DEP-POC-016"]["target_asset_id"] == "TRAC-C-01"
    assert by_id["DEP-POC-017"]["source_asset_id"] == "FDR-A-01"
    assert by_id["DEP-POC-017"]["target_asset_id"] == "SIG-A-01"
    assert by_id["DEP-POC-018"]["source_asset_id"] == "FDR-C-01"
    assert by_id["DEP-POC-018"]["target_asset_id"] == "SIG-C-01"

    # Rail never originates SUPPLIES edges; sources are Power only for these four.
    for edge in rail_edges:
        assert str(edge["source_asset_id"]) not in RAIL_ASSET_IDS
    for edge in DEPENDENCY_EDGES:
        src = str(edge["source_asset_id"])
        assert src not in RAIL_ASSET_IDS
        assert not src.startswith("SIG-")
        assert not src.startswith("TRAC-")
        assert not src.startswith("SID-")


def test_seed_idempotent_includes_rail_edges() -> None:
    first = seed_all()
    second = seed_all()
    assert first["dependencies"] == EXPECTED_DEPENDENCY_COUNT
    assert second["dependencies"] == EXPECTED_DEPENDENCY_COUNT

    db = SessionLocal()
    try:
        rows = db.query(AssetDependency).order_by(AssetDependency.id).all()
        assert len(rows) == EXPECTED_DEPENDENCY_COUNT
        assert {r.id for r in rows} == {e["id"] for e in DEPENDENCY_EDGES}

        for edge_id in sorted(_RAIL_EDGE_IDS):
            row = db.get(AssetDependency, edge_id)
            assert row is not None
            assert row.enabled is True
            assert row.dependency_type == DependencyType.SUPPLIES.value
            source = db.get(Asset, row.source_asset_id)
            target = db.get(Asset, row.target_asset_id)
            assert source is not None and source.utility_kind == "power"
            assert target is not None and target.utility_kind == "rail"
            assert target.id.startswith("TRAC-") or target.id.startswith("SIG-")
    finally:
        db.close()


def test_dependency_api_exposes_rail_edges() -> None:
    seed_all()
    client = TestClient(app)
    body = client.get("/api/dependencies").json()
    assert len(body) == EXPECTED_DEPENDENCY_COUNT

    power_edge = next(e for e in body if e["id"] == "DEP-POC-015")
    assert power_edge["source_asset_id"] == "FDR-A-01"
    assert power_edge["source_utility"] == "power"
    assert power_edge["target_asset_id"] == "TRAC-A-01"
    assert power_edge["target_utility"] == "rail"
    assert power_edge["dependency_type"] == "supplies"
    assert "not verified" in (power_edge.get("assumption_note") or "").lower()
    assert "Rail" in (power_edge.get("assumption_note") or "") or "rail" in (
        power_edge.get("assumption_note") or ""
    ).lower()

    sig_edge = next(e for e in body if e["id"] == "DEP-POC-017")
    assert sig_edge["source_asset_id"] == "FDR-A-01"
    assert sig_edge["target_asset_id"] == "SIG-A-01"
    assert sig_edge["target_utility"] == "rail"

    feeder = client.get("/api/dependencies/FDR-A-01").json()
    depended = {d["asset_id"] for d in feeder["depended_by"]}
    assert "TRAC-A-01" in depended
    assert "SIG-A-01" in depended

    trac = client.get("/api/dependencies/TRAC-A-01").json()
    assert {d["asset_id"] for d in trac["depends_on"]} == {"FDR-A-01"}
    assert trac["depended_by"] == []

    sig = client.get("/api/dependencies/SIG-A-01").json()
    assert {d["asset_id"] for d in sig["depends_on"]} == {"FDR-A-01"}
    assert sig["depended_by"] == []


def test_power_critical_impact_includes_rail_dependents() -> None:
    seed_all()
    db = SessionLocal()
    try:
        before_trac = float(db.get(Asset, "TRAC-A-01").health)
        before_sig = float(db.get(Asset, "SIG-A-01").health)
        impact = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="FDR-A-01",
            condition="critical",
        )
        assert impact["mutates_operational_state"] is False
        assert impact["physics_based"] is False
        affected_ids = {a["asset_id"] for a in impact["affected_assets"]}
        assert "TRAC-A-01" in affected_ids
        assert "SIG-A-01" in affected_ids
        assert "rail" in impact["affected_utilities"]
        assert any(
            "Illustrative POC" in n or "not verified" in n.lower()
            for n in impact["notes"]
        )

        db.refresh(db.get(Asset, "TRAC-A-01"))
        db.refresh(db.get(Asset, "SIG-A-01"))
        assert float(db.get(Asset, "TRAC-A-01").health) == before_trac
        assert float(db.get(Asset, "SIG-A-01").health) == before_sig

        zone_c = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="FDR-C-01",
            condition="critical",
        )
        before_trac_c = float(db.get(Asset, "TRAC-C-01").health)
        before_sig_c = float(db.get(Asset, "SIG-C-01").health)
        affected_c = {a["asset_id"] for a in zone_c["affected_assets"]}
        assert "TRAC-C-01" in affected_c
        assert "SIG-C-01" in affected_c
        assert "rail" in zone_c["affected_utilities"]
        db.refresh(db.get(Asset, "TRAC-C-01"))
        db.refresh(db.get(Asset, "SIG-C-01"))
        assert float(db.get(Asset, "TRAC-C-01").health) == before_trac_c
        assert float(db.get(Asset, "SIG-C-01").health) == before_sig_c
    finally:
        db.close()


def test_rail_critical_impact_does_not_propagate_upstream() -> None:
    seed_all()
    db = SessionLocal()
    try:
        impact = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="TRAC-A-01",
            condition="critical",
        )
        assert impact["affected_asset_count"] == 0
        assert impact["affected_utilities"] == []
        assert "power" not in impact["affected_utilities"]
        assert impact["direct_impacts"] == []
        assert impact["propagated_impacts"] == []

        sig_impact = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="SIG-A-01",
            condition="critical",
        )
        assert sig_impact["affected_asset_count"] == 0
    finally:
        db.close()


def test_digital_twin_power_critical_what_if_lists_rail() -> None:
    seed_all()
    db = SessionLocal()
    try:
        TelemetryService(db).persist_envelope(
            asset_id="FDR-A-01",
            metric_key="load_pct",
            envelope=TelemetryEnvelope(
                value=95.0,
                unit="%",
                quality="good",
                metric_key="load_pct",
            ),
            utility_kind="power",
            evaluate_power=False,
        )
        db.commit()
        before_trac = float(db.get(Asset, "TRAC-A-01").health)
        before_sig = float(db.get(Asset, "SIG-A-01").health)
    finally:
        db.close()

    client = TestClient(app)
    from app.utilities.power import health as power_health

    run = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "FDR-A-01",
            "parameter": "load_pct",
            "absolute_value": float(power_health.LOAD_CRITICAL),
        },
    )
    assert run.status_code == 200, run.text
    body = run.json()
    assert body["projected_condition"] == "CRITICAL"
    impact = body.get("dependency_impact")
    assert impact is not None
    assert impact.get("assessed") is True
    assert impact.get("hypothetical") is True
    assert impact.get("mutates_operational_state") is False
    assert "rail" in (impact.get("affected_utilities") or [])
    affected_ids = {a["asset_id"] for a in (impact.get("affected_assets") or [])}
    assert "TRAC-A-01" in affected_ids
    assert "SIG-A-01" in affected_ids

    note = str(impact.get("note") or "").lower()
    explanation = str(impact.get("explanation") or "").lower()
    assert "hypothetical" in note
    assert "illustrative poc" in note
    assert "not verified" in note
    assert "rail" in note
    assert "illustrative poc" in explanation
    assert "not verified" in explanation

    db = SessionLocal()
    try:
        assert float(db.get(Asset, "TRAC-A-01").health) == before_trac
        assert float(db.get(Asset, "SIG-A-01").health) == before_sig
    finally:
        db.close()


def test_cross_utility_oi_draft_distinct_from_rail_telemetry_no_auto_wo() -> None:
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

        recs = RecommendationService(db).list_recommendations()
        xu = [
            r
            for r in recs
            if r.source == "cross_utility" and r.affected_asset == "FDR-A-01"
        ]
        assert xu
        draft = xu[0]
        assert draft.rule_code == "cross_utility_dependency_impact"
        assert not str(draft.rule_code).startswith("rail_")
        desc = draft.description or ""
        assert "rail" in desc.lower() or "TRAC-A-01" in desc or "SIG-A-01" in desc
        ctx = draft.context or {}
        assert ctx.get("kind") == "cross_utility_dependency_impact"
        impact = ctx.get("impact") or {}
        assert "rail" in [str(u).lower() for u in (impact.get("affected_utilities") or [])]
        affected = {
            str(a.get("asset_id")) for a in (impact.get("affected_assets") or [])
        }
        assert "TRAC-A-01" in affected
        assert "SIG-A-01" in affected

        assert db.query(WorkOrder).count() == before_wo
    finally:
        asset = db.get(Asset, "FDR-A-01")
        if asset is not None:
            profile = dict(asset.profile or {})
            profile["condition"] = "healthy"
            asset.profile = profile
            db.commit()
        db.close()
