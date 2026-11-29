"""U3.10 — Power + Water → Airport illustrative POC dependency edges (zones A + C)."""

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
from app.utilities.airport.seed_catalog import AIRPORT_ASSET_IDS
from app.utilities.water import health as water_health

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
}
_AIRPORT_EDGE_IDS = {
    "DEP-POC-011",
    "DEP-POC-012",
    "DEP-POC-013",
    "DEP-POC-014",
}


def test_catalog_adds_power_and_water_to_airport_edges() -> None:
    ids = {e["id"] for e in DEPENDENCY_EDGES}
    assert _PRIOR_EDGE_IDS.issubset(ids)
    assert _AIRPORT_EDGE_IDS.issubset(ids)
    assert EXPECTED_DEPENDENCY_COUNT == 18
    assert len(DEPENDENCY_EDGES) == 18

    airport_edges = [e for e in DEPENDENCY_EDGES if e["id"] in _AIRPORT_EDGE_IDS]
    assert len(airport_edges) == 4
    for edge in airport_edges:
        src = str(edge["source_asset_id"])
        assert src.startswith("FDR-") or src.startswith("PMP-")
        assert edge["target_asset_id"].startswith("TRM-")
        assert edge["dependency_type"] == DependencyType.SUPPLIES.value
        assert edge["enabled"] is True
        note = str(edge.get("assumption_note") or "")
        assert "Illustrative POC" in note or "illustrative" in note.lower()
        assert "not verified" in note.lower()
        assert "Airport" in note or "airport" in note.lower()
        assert "dependent-only" in note.lower() or "dependent only" in note.lower()

    by_id = {e["id"]: e for e in DEPENDENCY_EDGES}
    assert by_id["DEP-POC-011"]["source_asset_id"] == "FDR-A-01"
    assert by_id["DEP-POC-011"]["target_asset_id"] == "TRM-A-01"
    assert by_id["DEP-POC-012"]["source_asset_id"] == "FDR-C-01"
    assert by_id["DEP-POC-012"]["target_asset_id"] == "TRM-C-01"
    assert by_id["DEP-POC-013"]["source_asset_id"] == "PMP-A-01"
    assert by_id["DEP-POC-013"]["target_asset_id"] == "TRM-A-01"
    assert by_id["DEP-POC-014"]["source_asset_id"] == "PMP-C-01"
    assert by_id["DEP-POC-014"]["target_asset_id"] == "TRM-C-01"

    # Airport never originates SUPPLIES edges.
    for edge in DEPENDENCY_EDGES:
        src = str(edge["source_asset_id"])
        assert src not in AIRPORT_ASSET_IDS
        assert not src.startswith("RWY-")
        assert not src.startswith("FUEL-")
        assert not src.startswith("TRM-")
        assert not src.startswith("APR-")


def test_seed_idempotent_includes_airport_edges() -> None:
    first = seed_all()
    second = seed_all()
    assert first["dependencies"] == EXPECTED_DEPENDENCY_COUNT
    assert second["dependencies"] == EXPECTED_DEPENDENCY_COUNT

    db = SessionLocal()
    try:
        rows = db.query(AssetDependency).order_by(AssetDependency.id).all()
        assert len(rows) == EXPECTED_DEPENDENCY_COUNT
        assert {r.id for r in rows} == {e["id"] for e in DEPENDENCY_EDGES}

        for edge_id, expected_source_util in (
            ("DEP-POC-011", "power"),
            ("DEP-POC-012", "power"),
            ("DEP-POC-013", "water"),
            ("DEP-POC-014", "water"),
        ):
            row = db.get(AssetDependency, edge_id)
            assert row is not None
            assert row.enabled is True
            assert row.dependency_type == DependencyType.SUPPLIES.value
            source = db.get(Asset, row.source_asset_id)
            target = db.get(Asset, row.target_asset_id)
            assert source is not None and source.utility_kind == expected_source_util
            assert target is not None and target.utility_kind == "airport"
            assert target.id.startswith("TRM-")
    finally:
        db.close()


def test_dependency_api_exposes_airport_edges() -> None:
    seed_all()
    client = TestClient(app)
    body = client.get("/api/dependencies").json()
    assert len(body) == EXPECTED_DEPENDENCY_COUNT

    power_edge = next(e for e in body if e["id"] == "DEP-POC-011")
    assert power_edge["source_asset_id"] == "FDR-A-01"
    assert power_edge["source_utility"] == "power"
    assert power_edge["target_asset_id"] == "TRM-A-01"
    assert power_edge["target_utility"] == "airport"
    assert power_edge["dependency_type"] == "supplies"
    assert "not verified" in (power_edge.get("assumption_note") or "").lower()

    water_edge = next(e for e in body if e["id"] == "DEP-POC-013")
    assert water_edge["source_asset_id"] == "PMP-A-01"
    assert water_edge["source_utility"] == "water"
    assert water_edge["target_asset_id"] == "TRM-A-01"
    assert water_edge["target_utility"] == "airport"
    assert "Airport" in (water_edge.get("assumption_note") or "") or "airport" in (
        water_edge.get("assumption_note") or ""
    ).lower()

    feeder = client.get("/api/dependencies/FDR-A-01").json()
    depended = {d["asset_id"] for d in feeder["depended_by"]}
    assert "TRM-A-01" in depended

    pump = client.get("/api/dependencies/PMP-A-01").json()
    assert "TRM-A-01" in {d["asset_id"] for d in pump["depended_by"]}

    trm = client.get("/api/dependencies/TRM-A-01").json()
    assert {d["asset_id"] for d in trm["depends_on"]} == {"FDR-A-01", "PMP-A-01"}
    assert trm["depended_by"] == []


def test_power_critical_impact_includes_airport_dependent() -> None:
    seed_all()
    db = SessionLocal()
    try:
        before_health = float(db.get(Asset, "TRM-A-01").health)
        impact = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="FDR-A-01",
            condition="critical",
        )
        assert impact["mutates_operational_state"] is False
        assert impact["physics_based"] is False
        affected_ids = {a["asset_id"] for a in impact["affected_assets"]}
        assert "TRM-A-01" in affected_ids
        assert "airport" in impact["affected_utilities"]
        assert any(
            "Illustrative POC" in n or "not verified" in n.lower()
            for n in impact["notes"]
        )

        db.refresh(db.get(Asset, "TRM-A-01"))
        assert float(db.get(Asset, "TRM-A-01").health) == before_health

        zone_c = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="FDR-C-01",
            condition="critical",
        )
        before_c = float(db.get(Asset, "TRM-C-01").health)
        assert "TRM-C-01" in {a["asset_id"] for a in zone_c["affected_assets"]}
        assert "airport" in zone_c["affected_utilities"]
        db.refresh(db.get(Asset, "TRM-C-01"))
        assert float(db.get(Asset, "TRM-C-01").health) == before_c
    finally:
        db.close()


def test_water_critical_impact_includes_airport_dependent() -> None:
    seed_all()
    db = SessionLocal()
    try:
        before_a = float(db.get(Asset, "TRM-A-01").health)
        before_c = float(db.get(Asset, "TRM-C-01").health)

        zone_a = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="PMP-A-01",
            condition="critical",
        )
        assert zone_a["mutates_operational_state"] is False
        assert "TRM-A-01" in {a["asset_id"] for a in zone_a["affected_assets"]}
        assert "airport" in zone_a["affected_utilities"]
        assert "FDR-A-01" not in {a["asset_id"] for a in zone_a["affected_assets"]}

        zone_c = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="PMP-C-01",
            condition="critical",
        )
        assert "TRM-C-01" in {a["asset_id"] for a in zone_c["affected_assets"]}
        assert "airport" in zone_c["affected_utilities"]

        db.refresh(db.get(Asset, "TRM-A-01"))
        db.refresh(db.get(Asset, "TRM-C-01"))
        assert float(db.get(Asset, "TRM-A-01").health) == before_a
        assert float(db.get(Asset, "TRM-C-01").health) == before_c
    finally:
        db.close()


def test_airport_critical_impact_does_not_propagate_upstream() -> None:
    seed_all()
    db = SessionLocal()
    try:
        impact = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="TRM-A-01",
            condition="critical",
        )
        assert impact["affected_asset_count"] == 0
        assert impact["affected_utilities"] == []
        assert "power" not in impact["affected_utilities"]
        assert "water" not in impact["affected_utilities"]
        assert impact["direct_impacts"] == []
        assert impact["propagated_impacts"] == []
    finally:
        db.close()


def test_digital_twin_power_critical_what_if_lists_airport() -> None:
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
        before_health = float(db.get(Asset, "TRM-A-01").health)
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
    assert "airport" in (impact.get("affected_utilities") or [])
    affected_ids = {a["asset_id"] for a in (impact.get("affected_assets") or [])}
    assert "TRM-A-01" in affected_ids

    note = str(impact.get("note") or "").lower()
    explanation = str(impact.get("explanation") or "").lower()
    assert "hypothetical" in note
    assert "illustrative poc" in note
    assert "not verified" in note
    assert "airport" in note
    assert "illustrative poc" in explanation
    assert "not verified" in explanation

    db = SessionLocal()
    try:
        assert float(db.get(Asset, "TRM-A-01").health) == before_health
    finally:
        db.close()


def test_digital_twin_water_critical_what_if_lists_airport() -> None:
    seed_all()
    db = SessionLocal()
    try:
        TelemetryService(db).persist_envelope(
            asset_id="PMP-A-01",
            metric_key="pressure",
            envelope=TelemetryEnvelope(
                value=2.5,
                unit="bar",
                quality="good",
                metric_key="pressure",
            ),
            utility_kind="water",
            evaluate_power=False,
        )
        db.commit()
        before_health = float(db.get(Asset, "TRM-A-01").health)
    finally:
        db.close()

    client = TestClient(app)
    run = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "PMP-A-01",
            "parameter": "pressure",
            "absolute_value": float(water_health.PRESSURE_CRITICAL_LOW),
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
    assert "airport" in (impact.get("affected_utilities") or [])
    affected_ids = {a["asset_id"] for a in (impact.get("affected_assets") or [])}
    assert "TRM-A-01" in affected_ids
    assert "FDR-A-01" not in affected_ids

    db = SessionLocal()
    try:
        assert float(db.get(Asset, "TRM-A-01").health) == before_health
    finally:
        db.close()


def test_cross_utility_oi_draft_distinct_from_airport_telemetry_no_auto_wo() -> None:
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
        assert not str(draft.rule_code).startswith("airport_")
        assert "airport" in (draft.description or "").lower() or "TRM-A-01" in (
            draft.description or ""
        )
        ctx = draft.context or {}
        assert ctx.get("kind") == "cross_utility_dependency_impact"
        impact = ctx.get("impact") or {}
        assert "airport" in [str(u).lower() for u in (impact.get("affected_utilities") or [])]
        assert "TRM-A-01" in {
            str(a.get("asset_id")) for a in (impact.get("affected_assets") or [])
        }

        assert db.query(WorkOrder).count() == before_wo
    finally:
        asset = db.get(Asset, "FDR-A-01")
        if asset is not None:
            profile = dict(asset.profile or {})
            profile["condition"] = "healthy"
            asset.profile = profile
            db.commit()
        db.close()
