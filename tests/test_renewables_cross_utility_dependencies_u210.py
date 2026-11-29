"""U2.10 — Power → Renewables illustrative POC dependency edges (zones A + C)."""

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
from app.utilities.renewables.seed_catalog import RENEWABLES_ASSET_IDS

_PRIOR_EDGE_IDS = {
    "DEP-POC-001",
    "DEP-POC-002",
    "DEP-POC-003",
    "DEP-POC-004",
    "DEP-POC-005",
    "DEP-POC-006",
    "DEP-POC-007",
    "DEP-POC-008",
}
_RENEWABLES_EDGE_IDS = {"DEP-POC-009", "DEP-POC-010"}


def test_catalog_adds_power_to_renewables_edges() -> None:
    ids = {e["id"] for e in DEPENDENCY_EDGES}
    assert _PRIOR_EDGE_IDS.issubset(ids)
    assert _RENEWABLES_EDGE_IDS.issubset(ids)
    assert EXPECTED_DEPENDENCY_COUNT == 18
    assert len(DEPENDENCY_EDGES) == 18

    renewables_edges = [e for e in DEPENDENCY_EDGES if e["id"] in _RENEWABLES_EDGE_IDS]
    assert len(renewables_edges) == 2
    for edge in renewables_edges:
        assert edge["source_asset_id"].startswith("FDR-")
        assert edge["target_asset_id"].startswith("INV-")
        assert edge["dependency_type"] == DependencyType.SUPPLIES.value
        assert edge["enabled"] is True
        note = str(edge.get("assumption_note") or "")
        assert "Illustrative POC" in note or "illustrative" in note.lower()
        assert "not verified" in note.lower()
        assert "dependent-only" in note.lower() or "dependent only" in note.lower()

    by_id = {e["id"]: e for e in DEPENDENCY_EDGES}
    assert by_id["DEP-POC-009"]["source_asset_id"] == "FDR-A-01"
    assert by_id["DEP-POC-009"]["target_asset_id"] == "INV-A-01"
    assert by_id["DEP-POC-010"]["source_asset_id"] == "FDR-C-01"
    assert by_id["DEP-POC-010"]["target_asset_id"] == "INV-C-01"

    # Renewables never originates SUPPLIES edges.
    for edge in DEPENDENCY_EDGES:
        src = str(edge["source_asset_id"])
        assert src not in RENEWABLES_ASSET_IDS
        assert not src.startswith("SOL-")
        assert not src.startswith("WT-")
        assert not src.startswith("INV-")


def test_seed_idempotent_includes_renewables_edges() -> None:
    first = seed_all()
    second = seed_all()
    assert first["dependencies"] == EXPECTED_DEPENDENCY_COUNT
    assert second["dependencies"] == EXPECTED_DEPENDENCY_COUNT

    db = SessionLocal()
    try:
        rows = db.query(AssetDependency).order_by(AssetDependency.id).all()
        assert len(rows) == EXPECTED_DEPENDENCY_COUNT
        assert {r.id for r in rows} == {e["id"] for e in DEPENDENCY_EDGES}

        for edge_id in _RENEWABLES_EDGE_IDS:
            row = db.get(AssetDependency, edge_id)
            assert row is not None
            assert row.enabled is True
            assert row.dependency_type == DependencyType.SUPPLIES.value
            source = db.get(Asset, row.source_asset_id)
            target = db.get(Asset, row.target_asset_id)
            assert source is not None and source.utility_kind == "power"
            assert target is not None and target.utility_kind == "renewables"
    finally:
        db.close()


def test_dependency_api_exposes_renewables_edges() -> None:
    seed_all()
    client = TestClient(app)
    body = client.get("/api/dependencies").json()
    assert len(body) == EXPECTED_DEPENDENCY_COUNT

    edge = next(e for e in body if e["id"] == "DEP-POC-009")
    assert edge["source_asset_id"] == "FDR-A-01"
    assert edge["source_utility"] == "power"
    assert edge["target_asset_id"] == "INV-A-01"
    assert edge["target_utility"] == "renewables"
    assert edge["dependency_type"] == "supplies"
    assert "not verified" in (edge.get("assumption_note") or "").lower()

    feeder = client.get("/api/dependencies/FDR-A-01").json()
    depended = {d["asset_id"] for d in feeder["depended_by"]}
    assert "INV-A-01" in depended
    assert "HVAC-A-01" in depended

    inv = client.get("/api/dependencies/INV-A-01").json()
    assert {d["asset_id"] for d in inv["depends_on"]} == {"FDR-A-01"}
    assert inv["depended_by"] == []


def test_power_critical_impact_includes_renewables_dependent() -> None:
    seed_all()
    db = SessionLocal()
    try:
        before_health = float(db.get(Asset, "INV-A-01").health)
        impact = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="FDR-A-01",
            condition="critical",
        )
        assert impact["mutates_operational_state"] is False
        assert impact["physics_based"] is False
        affected_ids = {a["asset_id"] for a in impact["affected_assets"]}
        assert "INV-A-01" in affected_ids
        assert "renewables" in impact["affected_utilities"]
        assert any(
            "Illustrative POC" in n or "not verified" in n.lower() for n in impact["notes"]
        )

        db.refresh(db.get(Asset, "INV-A-01"))
        assert float(db.get(Asset, "INV-A-01").health) == before_health

        zone_c = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="FDR-C-01",
            condition="critical",
        )
        assert "INV-C-01" in {a["asset_id"] for a in zone_c["affected_assets"]}
        assert "renewables" in zone_c["affected_utilities"]
    finally:
        db.close()


def test_renewables_critical_impact_does_not_propagate_upstream() -> None:
    seed_all()
    db = SessionLocal()
    try:
        impact = CrossUtilityImpactService(db).assess_asset_impact(
            asset_id="INV-A-01",
            condition="critical",
        )
        assert impact["affected_asset_count"] == 0
        assert impact["affected_utilities"] == []
        assert "power" not in impact["affected_utilities"]
        assert impact["direct_impacts"] == []
        assert impact["propagated_impacts"] == []
    finally:
        db.close()


def test_digital_twin_power_critical_what_if_lists_renewables() -> None:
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
    assert "renewables" in (impact.get("affected_utilities") or [])
    affected_ids = {a["asset_id"] for a in (impact.get("affected_assets") or [])}
    assert "INV-A-01" in affected_ids

    note = str(impact.get("note") or "").lower()
    explanation = str(impact.get("explanation") or "").lower()
    assert "hypothetical" in note
    assert "illustrative poc" in note
    assert "not verified" in note
    assert "illustrative poc" in explanation
    assert "not verified" in explanation
