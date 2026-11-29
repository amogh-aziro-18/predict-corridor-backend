"""Stage 7.1 — Power → Road illustrative POC dependency edges."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.schemas.telemetry import TelemetryEnvelope
from app.db.seed import seed_all
from app.db.seed.dependencies_catalog import (
    DEPENDENCY_ASSUMPTION_DISCLAIMER,
    DEPENDENCY_EDGES,
    EXPECTED_DEPENDENCY_COUNT,
)
from app.db.session import SessionLocal
from app.domain.enums import DependencyType
from app.domain.models import Asset, AssetDependency, WorkOrder
from app.main import app
from app.services.cross_utility_impact_service import CrossUtilityImpactService
from app.services.recommendation_service import (
    RecommendationService,
    _infer_recommendation_source,
)
from app.services.telemetry_service import TelemetryService
from app.utilities.road import health as road_health

_ORIGINAL_EDGE_IDS = {"DEP-POC-001", "DEP-POC-002", "DEP-POC-003", "DEP-POC-004"}
_ROAD_EDGE_IDS = {"DEP-POC-005", "DEP-POC-006"}


def test_catalog_preserves_original_edges_and_adds_power_to_road() -> None:
    ids = {e["id"] for e in DEPENDENCY_EDGES}
    assert _ORIGINAL_EDGE_IDS.issubset(ids)
    assert _ROAD_EDGE_IDS.issubset(ids)
    assert EXPECTED_DEPENDENCY_COUNT == 18

    road_edges = [e for e in DEPENDENCY_EDGES if e["id"] in _ROAD_EDGE_IDS]
    assert len(road_edges) == 2
    for edge in road_edges:
        assert edge["source_asset_id"].startswith("FDR-")
        assert edge["target_asset_id"].startswith("RD-")
        assert edge["dependency_type"] == DependencyType.SUPPLIES.value
        assert edge["enabled"] is True
        note = str(edge.get("assumption_note") or "")
        assert "Illustrative POC" in note or "illustrative" in note.lower()
        assert "not verified" in note.lower()

    # Exact approved pairs (zone-aligned).
    by_id = {e["id"]: e for e in DEPENDENCY_EDGES}
    assert by_id["DEP-POC-005"]["source_asset_id"] == "FDR-A-01"
    assert by_id["DEP-POC-005"]["target_asset_id"] == "RD-A-01"
    assert by_id["DEP-POC-006"]["source_asset_id"] == "FDR-C-01"
    assert by_id["DEP-POC-006"]["target_asset_id"] == "RD-C-01"

    # Road never originates SUPPLIES edges.
    for edge in DEPENDENCY_EDGES:
        src = str(edge["source_asset_id"])
        assert not src.startswith("RD-")
        assert not src.startswith("JCT-")


def test_seed_idempotent_includes_road_edges() -> None:
    first = seed_all()
    second = seed_all()
    assert first["dependencies"] == EXPECTED_DEPENDENCY_COUNT
    assert second["dependencies"] == EXPECTED_DEPENDENCY_COUNT

    db = SessionLocal()
    try:
        rows = db.query(AssetDependency).order_by(AssetDependency.id).all()
        assert len(rows) == EXPECTED_DEPENDENCY_COUNT
        assert {r.id for r in rows} == {e["id"] for e in DEPENDENCY_EDGES}

        for edge_id in _ROAD_EDGE_IDS:
            row = db.get(AssetDependency, edge_id)
            assert row is not None
            assert row.enabled is True
            assert row.dependency_type == DependencyType.SUPPLIES.value
            source = db.get(Asset, row.source_asset_id)
            target = db.get(Asset, row.target_asset_id)
            assert source is not None and source.utility_kind == "power"
            assert target is not None and target.utility_kind == "road"
    finally:
        db.close()


def test_dependency_api_exposes_road_edges_and_assumption_note() -> None:
    seed_all()
    client = TestClient(app)
    body = client.get("/api/dependencies").json()
    assert len(body) == EXPECTED_DEPENDENCY_COUNT

    road_edge = next(e for e in body if e["id"] == "DEP-POC-005")
    assert road_edge["source_asset_id"] == "FDR-A-01"
    assert road_edge["source_utility"] == "power"
    assert road_edge["target_asset_id"] == "RD-A-01"
    assert road_edge["target_utility"] == "road"
    assert road_edge["dependency_type"] == "supplies"
    assert road_edge.get("assumption_note")
    assert "not verified" in road_edge["assumption_note"].lower()

    feeder = client.get("/api/dependencies/FDR-A-01").json()
    depended = {d["asset_id"] for d in feeder["depended_by"]}
    assert "RD-A-01" in depended
    assert "PMP-A-01" in depended
    assert "POP-A-01" in depended

    road = client.get("/api/dependencies/RD-A-01").json()
    assert {d["asset_id"] for d in road["depends_on"]} == {"FDR-A-01"}
    assert road["depended_by"] == []
    assert any(
        "Illustrative POC" in (e.get("assumption_note") or "")
        or "not verified" in (e.get("assumption_note") or "").lower()
        for e in road["edges"]
    )


def test_power_critical_impact_includes_road_dependent() -> None:
    seed_all()
    db = SessionLocal()
    try:
        before_health = float(db.get(Asset, "RD-A-01").health)
        impact = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="FDR-A-01",
            condition="critical",
        )
        assert impact["mutates_operational_state"] is False
        assert impact["physics_based"] is False
        affected_ids = {a["asset_id"] for a in impact["affected_assets"]}
        assert "RD-A-01" in affected_ids
        assert "PMP-A-01" in affected_ids
        assert "road" in impact["affected_utilities"]
        assert any("Illustrative POC" in n or "not verified" in n.lower() for n in impact["notes"])

        # Non-mutating
        db.refresh(db.get(Asset, "RD-A-01"))
        assert float(db.get(Asset, "RD-A-01").health) == before_health
    finally:
        db.close()


def test_road_critical_impact_does_not_propagate_upstream() -> None:
    seed_all()
    db = SessionLocal()
    try:
        impact = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="RD-A-01",
            condition="critical",
        )
        assert impact["affected_asset_count"] == 0
        assert impact["affected_utilities"] == []
        assert "power" not in impact["affected_utilities"]
        assert impact["direct_impacts"] == []
        assert impact["propagated_impacts"] == []
    finally:
        db.close()


def test_digital_twin_power_critical_what_if_lists_road() -> None:
    seed_all()
    db = SessionLocal()
    try:
        # Ensure feeder has load_pct baseline for parameter what-if.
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
    finally:
        db.close()

    client = TestClient(app)
    run = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "FDR-A-01",
            "parameter": "load_pct",
            "absolute_value": 98.0,
        },
    )
    assert run.status_code == 200, run.text
    body = run.json()
    # load 98 may be CRITICAL depending on Power bands — force critical via absolute if needed
    if body.get("projected_condition") != "CRITICAL":
        # Re-run with a known critical absolute from Power health if available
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
    assert "road" in (impact.get("affected_utilities") or [])
    affected_ids = {a["asset_id"] for a in (impact.get("affected_assets") or [])}
    assert "RD-A-01" in affected_ids

    # Stage 7.4.1 — Twin dependency-impact honesty (illustrative POC + dependent-only).
    note = str(impact.get("note") or "").lower()
    explanation = str(impact.get("explanation") or "").lower()
    assert "hypothetical" in note
    assert "illustrative poc" in note
    assert "not verified" in note
    assert "dependent-only" in note or "dependent only" in note
    assert "power → road" in note or "power -> road" in note
    assert "illustrative poc" in explanation
    assert "not verified" in explanation
    assert "dependent-only" in explanation or "dependent only" in explanation
    assert "hypothetical" in explanation

    # Twin message for Road asset itself remains dependent-only.
    road_deps = client.get("/api/dependencies/RD-A-01").json()
    assert road_deps["depended_by"] == []


def test_road_critical_what_if_has_empty_downstream_impact() -> None:
    seed_all()
    db = SessionLocal()
    try:
        TelemetryService(db).persist_envelope(
            asset_id="RD-A-01",
            metric_key="congestion_index",
            envelope=TelemetryEnvelope(
                value=0.40,
                unit="0-1",
                quality="good",
                metric_key="congestion_index",
            ),
            utility_kind="road",
            evaluate_road=False,
        )
        db.commit()
    finally:
        db.close()

    client = TestClient(app)
    run = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "RD-A-01",
            "parameter": "congestion_index",
            "absolute_value": road_health.CONGESTION_CRITICAL,
        },
    )
    assert run.status_code == 200, run.text
    body = run.json()
    assert body["projected_condition"] == "critical"
    impact = body.get("dependency_impact")
    assert impact is not None
    assert impact.get("assessed") is True
    assert impact.get("affected_asset_count") == 0
    assert impact.get("affected_utilities") == []
    # Empty Road-origin impact still carries illustrative / dependent-only honesty.
    note = str(impact.get("note") or "").lower()
    explanation = str(impact.get("explanation") or "").lower()
    assert "illustrative poc" in note
    assert "dependent-only" in note or "dependent only" in note
    assert "illustrative poc" in explanation
    assert "no potential dependency impact" in explanation


def test_cross_utility_oi_distinct_from_road_telemetry_and_no_auto_wo() -> None:
    seed_all()
    db = SessionLocal()
    try:
        before_wo = db.query(WorkOrder).count()
        asset = db.get(Asset, "FDR-A-01")
        assert asset is not None
        profile = dict(asset.profile or {})
        profile["condition"] = "critical"
        profile["condition_alert_codes"] = ["load_critical"]
        asset.profile = profile
        db.commit()

        recs = RecommendationService(db).list_recommendations()
        xu = [
            r
            for r in recs
            if r.source == "cross_utility" and r.affected_asset == "FDR-A-01"
        ]
        assert xu, "Expected cross_utility draft for critical feeder"
        assert all(_infer_recommendation_source(r.rule_code) == "cross_utility" for r in xu)
        text = " ".join(
            f"{r.description or ''} {r.recommendation or ''} {r.context or ''}"
            for r in xu
        ).lower()
        assert "road" in text or "rd-a-01" in text

        road_telem = [r for r in recs if (r.rule_code or "").startswith("road_")]
        for r in road_telem:
            assert r.source == "telemetry"
            assert not (r.rule_code or "").startswith("cross_utility_")

        assert db.query(WorkOrder).count() == before_wo
    finally:
        # Restore feeder condition so later suites are not poisoned in shared DB.
        asset = db.get(Asset, "FDR-A-01")
        if asset is not None:
            profile = dict(asset.profile or {})
            profile["condition"] = "healthy"
            profile["condition_alert_codes"] = []
            asset.profile = profile
            db.commit()
        db.close()


def test_existing_water_gas_communications_targets_unchanged() -> None:
    seed_all()
    client = TestClient(app)
    body = client.get("/api/dependencies").json()
    by_id = {e["id"]: e for e in body}
    assert by_id["DEP-POC-001"]["target_asset_id"] == "PMP-A-01"
    assert by_id["DEP-POC-002"]["target_asset_id"] == "CMP-A-01"
    assert by_id["DEP-POC-003"]["target_asset_id"] == "PMP-C-01"
    assert by_id["DEP-POC-004"]["target_asset_id"] == "POP-A-01"
    assert DEPENDENCY_ASSUMPTION_DISCLAIMER
