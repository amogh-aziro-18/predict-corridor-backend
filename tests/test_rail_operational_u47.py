"""U4.7 — Rail technicians + seed work orders (human-initiated assign path)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.api.schemas.telemetry import TelemetryEnvelope
from app.db.seed import seed_all
from app.db.seed.technicians_catalog import (
    AIRPORT_TECHNICIAN_IDS,
    BUILDINGS_TECHNICIAN_IDS,
    COMMUNICATIONS_TECHNICIAN_IDS,
    GAS_TECHNICIAN_IDS,
    POWER_TECHNICIAN_IDS,
    RAIL_TECHNICIAN_IDS,
    RENEWABLES_TECHNICIAN_IDS,
    ROAD_TECHNICIAN_IDS,
    TECHNICIANS,
    WATER_TECHNICIAN_IDS,
)
from app.db.seed.work_orders_catalog import WORK_ORDERS
from app.db.session import SessionLocal
from app.domain.models import WorkOrder
from app.domain.repositories import WorkOrderRepository
from app.main import app
from app.services.telemetry_service import TelemetryService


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


def test_rail_technicians_seeded_and_filterable(client: TestClient) -> None:
    seed_all()
    seed_all()
    body = client.get("/api/technicians").json()
    ids = {row["id"] for row in body}
    assert len(RAIL_TECHNICIAN_IDS) == 4
    assert RAIL_TECHNICIAN_IDS == (
        "TEC-RL-01",
        "TEC-RL-02",
        "TEC-RL-03",
        "TEC-RL-04",
    )
    for tid in RAIL_TECHNICIAN_IDS:
        assert tid in ids
    rows = [r for r in body if r["id"] in RAIL_TECHNICIAN_IDS]
    assert all(r["utility_kinds"] == ["rail"] for r in rows)
    assert {r["primary_zone_id"] for r in rows} == {
        "zone-a",
        "zone-b",
        "zone-c",
        "zone-d",
    }
    # Mix availability: 3 available / 1 on_task (Airport/Renewables parity).
    avail = {r["id"]: r["availability"] for r in rows}
    assert avail["TEC-RL-03"] == "on_task"
    assert sum(1 for v in avail.values() if v == "available") == 3

    rail = client.get("/api/technicians", params={"utility": "rail"}).json()
    rail_ids = {r["id"] for r in rail}
    assert set(RAIL_TECHNICIAN_IDS).issubset(rail_ids)
    assert not set(WATER_TECHNICIAN_IDS) & rail_ids
    assert not set(POWER_TECHNICIAN_IDS) & rail_ids
    assert not set(GAS_TECHNICIAN_IDS) & rail_ids
    assert not set(COMMUNICATIONS_TECHNICIAN_IDS) & rail_ids
    assert not set(ROAD_TECHNICIAN_IDS) & rail_ids
    assert not set(BUILDINGS_TECHNICIAN_IDS) & rail_ids
    assert not set(RENEWABLES_TECHNICIAN_IDS) & rail_ids
    assert not set(AIRPORT_TECHNICIAN_IDS) & rail_ids
    # Multi-domain tech remains Water/Power/Gas only (Rail specialist-only).
    assert "TEC-M-01" not in rail_ids
    assert "TEC-APT-01" not in rail_ids
    assert "TEC-REN-01" not in rail_ids
    assert "TEC-B-01" not in rail_ids


def test_rail_seed_work_orders_present(client: TestClient) -> None:
    seed_all()
    seed_all()
    listed = client.get("/api/work-orders", params={"utility": "rail"}).json()
    by_id = {w["id"]: w for w in listed}
    assert "WO-SEED-012" in by_id
    assert "WO-SEED-013" in by_id

    wo12 = by_id["WO-SEED-012"]
    assert wo12["asset_id"] == "SIG-C-01"
    assert wo12["utility"] == "rail"
    assert wo12["status"] == "open"
    assert wo12["assigned_technician_id"] is None
    assert wo12["priority"] == "high"

    wo13 = by_id["WO-SEED-013"]
    assert wo13["asset_id"] == "SID-A-01"
    assert wo13["utility"] == "rail"
    assert wo13["status"] == "open"
    assert wo13["assigned_technician_id"] is None
    assert wo13["priority"] == "medium"


def test_rail_seed_idempotent_counts() -> None:
    first = seed_all()
    second = seed_all()
    assert first["technicians"] == len(TECHNICIANS)
    assert second["technicians"] == len(TECHNICIANS)
    assert first["work_orders"] == len(WORK_ORDERS)
    assert second["work_orders"] == len(WORK_ORDERS)
    assert len(WORK_ORDERS) == 13
    assert len(RAIL_TECHNICIAN_IDS) == 4


def test_rail_wo_assign_rejects_multi_accepts_specialist(
    client: TestClient,
) -> None:
    seed_all()
    created = client.post(
        "/api/work-orders",
        json={
            "asset_id": "SIG-C-01",
            "title": "U4.7 Rail assign path WO",
            "priority": "high",
            "source": "manual",
            "created_by": "u47-rail-test",
        },
    )
    assert created.status_code in {200, 201}, created.text
    wo_id = created.json()["id"]
    try:
        assert created.json()["utility"] == "rail"
        assert created.json()["status"] == "open"
        assert created.json()["assigned_technician_id"] is None

        multi = client.get("/api/technicians/TEC-M-01").json()
        assert "rail" not in {
            str(k).lower() for k in (multi.get("utility_kinds") or [])
        }
        bad_multi = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "assigned",
                "assigned_technician_id": "TEC-M-01",
                "actor": "u47-rail-test",
            },
        )
        assert bad_multi.status_code in {400, 422}, bad_multi.text
        detail = str(bad_multi.json()).lower()
        assert "qualified" in detail
        assert "rail" in detail

        # Airport specialist is not Rail-qualified.
        bad_apt = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "assigned",
                "assigned_technician_id": "TEC-APT-01",
                "actor": "u47-rail-test",
            },
        )
        assert bad_apt.status_code in {400, 422}, bad_apt.text
        assert "qualified" in str(bad_apt.json()).lower()

        assigned = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "assigned",
                "assigned_technician_id": "TEC-RL-01",
                "actor": "u47-rail-test",
            },
        )
        assert assigned.status_code == 200, assigned.text
        got = client.get(f"/api/work-orders/{wo_id}").json()
        assert got["status"] == "assigned"
        assert got["assigned_technician_id"] == "TEC-RL-01"
        assert got["utility"] == "rail"
        assert got["asset_id"] == "SIG-C-01"

        # Traction asset also accepts Rail specialist.
        traction = client.post(
            "/api/work-orders",
            json={
                "asset_id": "TRAC-B-01",
                "title": "U4.7 Traction assign WO",
                "priority": "medium",
                "source": "manual",
                "created_by": "u47-rail-test",
            },
        )
        assert traction.status_code in {200, 201}, traction.text
        traction_id = traction.json()["id"]
        try:
            ok = client.patch(
                f"/api/work-orders/{traction_id}/status",
                json={
                    "status": "assigned",
                    "assigned_technician_id": "TEC-RL-02",
                    "actor": "u47-rail-test",
                },
            )
            assert ok.status_code == 200, ok.text
            assert (
                client.get(f"/api/work-orders/{traction_id}").json()[
                    "assigned_technician_id"
                ]
                == "TEC-RL-02"
            )
        finally:
            _delete_wo(traction_id)
    finally:
        _delete_wo(wo_id)


def test_evaluate_alerts_path_creates_no_work_orders() -> None:
    """Spot-check: telemetry evaluate + alert sync does not auto-create WOs."""
    seed_all()
    db = SessionLocal()
    try:
        before = db.query(WorkOrder).count()
        from app.domain.models import Telemetry

        db.query(Telemetry).filter(
            Telemetry.sensor_id == "SNS-SIG-A-01-signal_ok"
        ).delete(synchronize_session=False)
        db.commit()

        svc = TelemetryService(db)
        svc.persist_envelope(
            asset_id="SIG-A-01",
            metric_key="signal_ok",
            envelope=TelemetryEnvelope(
                value=0.0,
                unit="0-1",
                quality="good",
                metric_key="signal_ok",
                recorded_at=datetime.now(timezone.utc),
            ),
            utility_kind="rail",
            commit=True,
            evaluate_rail=True,
        )
        assert db.query(WorkOrder).count() == before
    finally:
        db.close()
