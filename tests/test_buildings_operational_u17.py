"""U1.7 — Buildings technicians + seed work orders (human-initiated assign path)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.db.seed import seed_all
from app.db.seed.technicians_catalog import (
    BUILDINGS_TECHNICIAN_IDS,
    COMMUNICATIONS_TECHNICIAN_IDS,
    GAS_TECHNICIAN_IDS,
    POWER_TECHNICIAN_IDS,
    ROAD_TECHNICIAN_IDS,
    TECHNICIANS,
    WATER_TECHNICIAN_IDS,
)
from app.db.seed.work_orders_catalog import WORK_ORDERS
from app.db.session import SessionLocal
from app.domain.repositories import WorkOrderRepository
from app.main import app


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def _delete_wo(wo_id: str) -> None:
    db = SessionLocal()
    try:
        repo = WorkOrderRepository(db)
        row = repo.get(wo_id)
        if row:
            repo.delete(row)
    finally:
        db.close()


def test_buildings_technicians_seeded_and_filterable(client: TestClient) -> None:
    seed_all()
    seed_all()
    body = client.get("/api/technicians").json()
    ids = {row["id"] for row in body}
    assert len(BUILDINGS_TECHNICIAN_IDS) == 4
    assert BUILDINGS_TECHNICIAN_IDS == (
        "TEC-B-BLD-01",
        "TEC-B-BLD-02",
        "TEC-B-BLD-03",
        "TEC-B-BLD-04",
    )
    for tid in BUILDINGS_TECHNICIAN_IDS:
        assert tid in ids
    rows = [r for r in body if r["id"] in BUILDINGS_TECHNICIAN_IDS]
    assert all(r["utility_kinds"] == ["buildings"] for r in rows)
    assert {r["primary_zone_id"] for r in rows} == {
        "zone-a",
        "zone-b",
        "zone-c",
        "zone-d",
    }

    buildings = client.get("/api/technicians", params={"utility": "buildings"}).json()
    buildings_ids = {r["id"] for r in buildings}
    assert set(BUILDINGS_TECHNICIAN_IDS).issubset(buildings_ids)
    assert not set(WATER_TECHNICIAN_IDS) & buildings_ids
    assert not set(POWER_TECHNICIAN_IDS) & buildings_ids
    assert not set(GAS_TECHNICIAN_IDS) & buildings_ids
    assert not set(COMMUNICATIONS_TECHNICIAN_IDS) & buildings_ids
    assert not set(ROAD_TECHNICIAN_IDS) & buildings_ids
    # Multi-domain tech remains Water/Power/Gas only (Buildings specialist-only).
    assert "TEC-M-01" not in buildings_ids
    # Water still owns legacy TEC-B-01 / TEC-B-02 — not Buildings specialists.
    assert "TEC-B-01" not in buildings_ids
    assert "TEC-B-02" not in buildings_ids


def test_buildings_seed_work_orders_present(client: TestClient) -> None:
    seed_all()
    seed_all()
    listed = client.get("/api/work-orders", params={"utility": "buildings"}).json()
    by_id = {w["id"]: w for w in listed}
    assert "WO-SEED-006" in by_id
    assert "WO-SEED-007" in by_id

    wo6 = by_id["WO-SEED-006"]
    assert wo6["asset_id"] == "HVAC-C-01"
    assert wo6["utility"] == "buildings"
    assert wo6["status"] == "open"
    assert wo6["assigned_technician_id"] is None
    assert wo6["priority"] == "high"

    wo7 = by_id["WO-SEED-007"]
    assert wo7["asset_id"] == "FIRE-A-01"
    assert wo7["utility"] == "buildings"
    assert wo7["status"] == "open"
    assert wo7["assigned_technician_id"] is None
    assert wo7["priority"] == "medium"


def test_buildings_seed_idempotent_counts() -> None:
    first = seed_all()
    second = seed_all()
    assert first["technicians"] == len(TECHNICIANS)
    assert second["technicians"] == len(TECHNICIANS)
    assert first["work_orders"] == len(WORK_ORDERS)
    assert second["work_orders"] == len(WORK_ORDERS)
    assert len(WORK_ORDERS) == 13


def test_buildings_wo_assign_rejects_multi_accepts_specialist(
    client: TestClient,
) -> None:
    seed_all()
    created = client.post(
        "/api/work-orders",
        json={
            "asset_id": "HVAC-C-01",
            "title": "U1.7 Buildings assign path WO",
            "priority": "high",
            "source": "manual",
            "created_by": "u17-buildings-test",
        },
    )
    assert created.status_code in {200, 201}, created.text
    wo_id = created.json()["id"]
    try:
        assert created.json()["utility"] == "buildings"
        assert created.json()["status"] == "open"
        assert created.json()["assigned_technician_id"] is None

        multi = client.get("/api/technicians/TEC-M-01").json()
        assert "buildings" not in {
            str(k).lower() for k in (multi.get("utility_kinds") or [])
        }
        bad_multi = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "assigned",
                "assigned_technician_id": "TEC-M-01",
                "actor": "u17-buildings-test",
            },
        )
        assert bad_multi.status_code in {400, 422}, bad_multi.text
        detail = str(bad_multi.json()).lower()
        assert "qualified" in detail
        assert "buildings" in detail

        # Water legacy TEC-B-01 is water-only — not Buildings.
        bad_water = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "assigned",
                "assigned_technician_id": "TEC-B-01",
                "actor": "u17-buildings-test",
            },
        )
        assert bad_water.status_code in {400, 422}, bad_water.text
        assert "qualified" in str(bad_water.json()).lower()

        assigned = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "assigned",
                "assigned_technician_id": "TEC-B-BLD-01",
                "actor": "u17-buildings-test",
            },
        )
        assert assigned.status_code == 200, assigned.text
        got = client.get(f"/api/work-orders/{wo_id}").json()
        assert got["status"] == "assigned"
        assert got["assigned_technician_id"] == "TEC-B-BLD-01"
        assert got["utility"] == "buildings"
        assert got["asset_id"] == "HVAC-C-01"

        # Fire asset also accepts Buildings specialist.
        fire = client.post(
            "/api/work-orders",
            json={
                "asset_id": "FIRE-A-01",
                "title": "U1.7 Fire panel assign WO",
                "priority": "medium",
                "source": "manual",
                "created_by": "u17-buildings-test",
            },
        )
        assert fire.status_code in {200, 201}, fire.text
        fire_id = fire.json()["id"]
        try:
            ok = client.patch(
                f"/api/work-orders/{fire_id}/status",
                json={
                    "status": "assigned",
                    "assigned_technician_id": "TEC-B-BLD-02",
                    "actor": "u17-buildings-test",
                },
            )
            assert ok.status_code == 200, ok.text
            assert (
                client.get(f"/api/work-orders/{fire_id}").json()[
                    "assigned_technician_id"
                ]
                == "TEC-B-BLD-02"
            )
        finally:
            _delete_wo(fire_id)
    finally:
        _delete_wo(wo_id)
