"""U1.10 — Power → Buildings illustrative POC dependency edges."""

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
from app.domain.models import Asset, AssetDependency
from app.main import app
from app.services.cross_utility_impact_service import CrossUtilityImpactService
from app.services.telemetry_service import TelemetryService
from app.utilities.buildings import health as buildings_health
from app.utilities.buildings.seed_catalog import BUILDINGS_ASSET_IDS

_PRIOR_EDGE_IDS = {
    "DEP-POC-001",
    "DEP-POC-002",
    "DEP-POC-003",
    "DEP-POC-004",
    "DEP-POC-005",
    "DEP-POC-006",
}
_BUILDINGS_EDGE_IDS = {"DEP-POC-007", "DEP-POC-008"}


def test_catalog_adds_power_to_buildings_edges() -> None:
    ids = {e["id"] for e in DEPENDENCY_EDGES}
    assert _PRIOR_EDGE_IDS.issubset(ids)
    assert _BUILDINGS_EDGE_IDS.issubset(ids)
    assert EXPECTED_DEPENDENCY_COUNT == 18

    buildings_edges = [e for e in DEPENDENCY_EDGES if e["id"] in _BUILDINGS_EDGE_IDS]
    assert len(buildings_edges) == 2
    for edge in buildings_edges:
        assert edge["source_asset_id"].startswith("FDR-")
        assert edge["target_asset_id"].startswith("HVAC-")
        assert edge["dependency_type"] == DependencyType.SUPPLIES.value
        assert edge["enabled"] is True
        note = str(edge.get("assumption_note") or "")
        assert "Illustrative POC" in note or "illustrative" in note.lower()
        assert "not verified" in note.lower()
        assert "dependent-only" in note.lower() or "dependent only" in note.lower()

    by_id = {e["id"]: e for e in DEPENDENCY_EDGES}
    assert by_id["DEP-POC-007"]["source_asset_id"] == "FDR-A-01"
    assert by_id["DEP-POC-007"]["target_asset_id"] == "HVAC-A-01"
    assert by_id["DEP-POC-008"]["source_asset_id"] == "FDR-C-01"
    assert by_id["DEP-POC-008"]["target_asset_id"] == "HVAC-C-01"

    # Buildings never originates SUPPLIES edges.
    for edge in DEPENDENCY_EDGES:
        src = str(edge["source_asset_id"])
        assert src not in BUILDINGS_ASSET_IDS
        assert not src.startswith("ADM-")
        assert not src.startswith("HVAC-")
        assert not src.startswith("FIRE-")
        assert not src.startswith("UTIL-")


def test_seed_idempotent_includes_buildings_edges() -> None:
    first = seed_all()
    second = seed_all()
    assert first["dependencies"] == EXPECTED_DEPENDENCY_COUNT
    assert second["dependencies"] == EXPECTED_DEPENDENCY_COUNT

    db = SessionLocal()
    try:
        rows = db.query(AssetDependency).order_by(AssetDependency.id).all()
        assert len(rows) == EXPECTED_DEPENDENCY_COUNT
        assert {r.id for r in rows} == {e["id"] for e in DEPENDENCY_EDGES}

        for edge_id in _BUILDINGS_EDGE_IDS:
            row = db.get(AssetDependency, edge_id)
            assert row is not None
            assert row.enabled is True
            assert row.dependency_type == DependencyType.SUPPLIES.value
            source = db.get(Asset, row.source_asset_id)
            target = db.get(Asset, row.target_asset_id)
            assert source is not None and source.utility_kind == "power"
            assert target is not None and target.utility_kind == "buildings"
    finally:
        db.close()


def test_dependency_api_exposes_buildings_edges() -> None:
    seed_all()
    client = TestClient(app)
    body = client.get("/api/dependencies").json()
    assert len(body) == EXPECTED_DEPENDENCY_COUNT

    edge = next(e for e in body if e["id"] == "DEP-POC-007")
    assert edge["source_asset_id"] == "FDR-A-01"
    assert edge["source_utility"] == "power"
    assert edge["target_asset_id"] == "HVAC-A-01"
    assert edge["target_utility"] == "buildings"
    assert edge["dependency_type"] == "supplies"
    assert "not verified" in (edge.get("assumption_note") or "").lower()

    feeder = client.get("/api/dependencies/FDR-A-01").json()
    depended = {d["asset_id"] for d in feeder["depended_by"]}
    assert "HVAC-A-01" in depended
    assert "RD-A-01" in depended

    hvac = client.get("/api/dependencies/HVAC-A-01").json()
    assert {d["asset_id"] for d in hvac["depends_on"]} == {"FDR-A-01"}
    assert hvac["depended_by"] == []


def test_power_critical_impact_includes_buildings_dependent() -> None:
    seed_all()
    db = SessionLocal()
    try:
        before_health = float(db.get(Asset, "HVAC-A-01").health)
        impact = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="FDR-A-01",
            condition="critical",
        )
        assert impact["mutates_operational_state"] is False
        assert impact["physics_based"] is False
        affected_ids = {a["asset_id"] for a in impact["affected_assets"]}
        assert "HVAC-A-01" in affected_ids
        assert "buildings" in impact["affected_utilities"]
        assert any(
            "Illustrative POC" in n or "not verified" in n.lower() for n in impact["notes"]
        )

        db.refresh(db.get(Asset, "HVAC-A-01"))
        assert float(db.get(Asset, "HVAC-A-01").health) == before_health

        zone_c = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="FDR-C-01",
            condition="critical",
        )
        assert "HVAC-C-01" in {a["asset_id"] for a in zone_c["affected_assets"]}
        assert "buildings" in zone_c["affected_utilities"]
    finally:
        db.close()


def test_buildings_critical_impact_does_not_propagate_upstream() -> None:
    seed_all()
    db = SessionLocal()
    try:
        impact = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="HVAC-A-01",
            condition="critical",
        )
        assert impact["affected_asset_count"] == 0
        assert impact["affected_utilities"] == []
        assert "power" not in impact["affected_utilities"]
        assert impact["direct_impacts"] == []
        assert impact["propagated_impacts"] == []
    finally:
        db.close()


def test_digital_twin_power_critical_what_if_lists_buildings() -> None:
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
    assert "buildings" in (impact.get("affected_utilities") or [])
    affected_ids = {a["asset_id"] for a in (impact.get("affected_assets") or [])}
    assert "HVAC-A-01" in affected_ids

    note = str(impact.get("note") or "").lower()
    explanation = str(impact.get("explanation") or "").lower()
    assert "hypothetical" in note
    assert "illustrative poc" in note
    assert "not verified" in note
    assert "dependent-only" in note or "dependent only" in note
    assert "buildings" in note
    assert "illustrative poc" in explanation
    assert "not verified" in explanation


def test_buildings_critical_what_if_has_empty_downstream_impact() -> None:
    seed_all()
    db = SessionLocal()
    try:
        TelemetryService(db).persist_envelope(
            asset_id="HVAC-C-01",
            metric_key="hvac_load_pct",
            envelope=TelemetryEnvelope(
                value=62.0,
                unit="%",
                quality="good",
                metric_key="hvac_load_pct",
            ),
            utility_kind="buildings",
            evaluate_buildings=False,
        )
        db.commit()
    finally:
        db.close()

    client = TestClient(app)
    run = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "HVAC-C-01",
            "parameter": "hvac_load_pct",
            "absolute_value": buildings_health.LOAD_CRITICAL,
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
    note = str(impact.get("note") or "").lower()
    explanation = str(impact.get("explanation") or "").lower()
    assert "illustrative poc" in note
    assert "dependent-only" in note or "dependent only" in note
    assert impact.get("mutates_operational_state") is False
    assert "illustrative poc" in explanation
    assert "no potential dependency impact" in explanation

    hvac_deps = client.get("/api/dependencies/HVAC-C-01").json()
    assert hvac_deps["depended_by"] == []
