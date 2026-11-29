"""U3.7 — Airport technicians + seed work orders (human-initiated assign path)."""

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


def test_airport_technicians_seeded_and_filterable(client: TestClient) -> None:
    seed_all()
    seed_all()
    body = client.get("/api/technicians").json()
    ids = {row["id"] for row in body}
    assert len(AIRPORT_TECHNICIAN_IDS) == 4
    assert AIRPORT_TECHNICIAN_IDS == (
        "TEC-APT-01",
        "TEC-APT-02",
        "TEC-APT-03",
        "TEC-APT-04",
    )
    for tid in AIRPORT_TECHNICIAN_IDS:
        assert tid in ids
    rows = [r for r in body if r["id"] in AIRPORT_TECHNICIAN_IDS]
    assert all(r["utility_kinds"] == ["airport"] for r in rows)
    assert {r["primary_zone_id"] for r in rows} == {
        "zone-a",
        "zone-b",
        "zone-c",
        "zone-d",
    }
    # Mix availability: 3 available / 1 on_task (Renewables parity).
    avail = {r["id"]: r["availability"] for r in rows}
    assert avail["TEC-APT-03"] == "on_task"
    assert sum(1 for v in avail.values() if v == "available") == 3

    airport = client.get("/api/technicians", params={"utility": "airport"}).json()
    airport_ids = {r["id"] for r in airport}
    assert set(AIRPORT_TECHNICIAN_IDS).issubset(airport_ids)
    assert not set(WATER_TECHNICIAN_IDS) & airport_ids
    assert not set(POWER_TECHNICIAN_IDS) & airport_ids
    assert not set(GAS_TECHNICIAN_IDS) & airport_ids
    assert not set(COMMUNICATIONS_TECHNICIAN_IDS) & airport_ids
    assert not set(ROAD_TECHNICIAN_IDS) & airport_ids
    assert not set(BUILDINGS_TECHNICIAN_IDS) & airport_ids
    assert not set(RENEWABLES_TECHNICIAN_IDS) & airport_ids
    # Multi-domain tech remains Water/Power/Gas only (Airport specialist-only).
    assert "TEC-M-01" not in airport_ids
    # Water still owns legacy TEC-B-01 — not Airport.
    assert "TEC-B-01" not in airport_ids
    assert "TEC-REN-01" not in airport_ids


def test_airport_seed_work_orders_present(client: TestClient) -> None:
    seed_all()
    seed_all()
    listed = client.get("/api/work-orders", params={"utility": "airport"}).json()
    by_id = {w["id"]: w for w in listed}
    assert "WO-SEED-010" in by_id
    assert "WO-SEED-011" in by_id

    wo10 = by_id["WO-SEED-010"]
    assert wo10["asset_id"] == "FUEL-C-01"
    assert wo10["utility"] == "airport"
    assert wo10["status"] == "open"
    assert wo10["assigned_technician_id"] is None
    assert wo10["priority"] == "high"

    wo11 = by_id["WO-SEED-011"]
    assert wo11["asset_id"] == "RWY-A-01"
    assert wo11["utility"] == "airport"
    assert wo11["status"] == "open"
    assert wo11["assigned_technician_id"] is None
    assert wo11["priority"] == "medium"


def test_airport_seed_idempotent_counts() -> None:
    first = seed_all()
    second = seed_all()
    assert first["technicians"] == len(TECHNICIANS)
    assert second["technicians"] == len(TECHNICIANS)
    assert first["work_orders"] == len(WORK_ORDERS)
    assert second["work_orders"] == len(WORK_ORDERS)
    assert len(WORK_ORDERS) == 13
    assert len(AIRPORT_TECHNICIAN_IDS) == 4


def test_airport_wo_assign_rejects_multi_accepts_specialist(
    client: TestClient,
) -> None:
    seed_all()
    created = client.post(
        "/api/work-orders",
        json={
            "asset_id": "FUEL-C-01",
            "title": "U3.7 Airport assign path WO",
            "priority": "high",
            "source": "manual",
            "created_by": "u37-airport-test",
        },
    )
    assert created.status_code in {200, 201}, created.text
    wo_id = created.json()["id"]
    try:
        assert created.json()["utility"] == "airport"
        assert created.json()["status"] == "open"
        assert created.json()["assigned_technician_id"] is None

        multi = client.get("/api/technicians/TEC-M-01").json()
        assert "airport" not in {
            str(k).lower() for k in (multi.get("utility_kinds") or [])
        }
        bad_multi = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "assigned",
                "assigned_technician_id": "TEC-M-01",
                "actor": "u37-airport-test",
            },
        )
        assert bad_multi.status_code in {400, 422}, bad_multi.text
        detail = str(bad_multi.json()).lower()
        assert "qualified" in detail
        assert "airport" in detail

        # Renewables specialist is not Airport-qualified.
        bad_ren = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "assigned",
                "assigned_technician_id": "TEC-REN-01",
                "actor": "u37-airport-test",
            },
        )
        assert bad_ren.status_code in {400, 422}, bad_ren.text
        assert "qualified" in str(bad_ren.json()).lower()

        assigned = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "assigned",
                "assigned_technician_id": "TEC-APT-02",
                "actor": "u37-airport-test",
            },
        )
        assert assigned.status_code == 200, assigned.text
        got = client.get(f"/api/work-orders/{wo_id}").json()
        assert got["status"] == "assigned"
        assert got["assigned_technician_id"] == "TEC-APT-02"
        assert got["utility"] == "airport"
        assert got["asset_id"] == "FUEL-C-01"

        # Lighting asset also accepts Airport specialist.
        lighting = client.post(
            "/api/work-orders",
            json={
                "asset_id": "RWY-A-01",
                "title": "U3.7 Lighting assign WO",
                "priority": "medium",
                "source": "manual",
                "created_by": "u37-airport-test",
            },
        )
        assert lighting.status_code in {200, 201}, lighting.text
        lighting_id = lighting.json()["id"]
        try:
            ok = client.patch(
                f"/api/work-orders/{lighting_id}/status",
                json={
                    "status": "assigned",
                    "assigned_technician_id": "TEC-APT-01",
                    "actor": "u37-airport-test",
                },
            )
            assert ok.status_code == 200, ok.text
            assert (
                client.get(f"/api/work-orders/{lighting_id}").json()[
                    "assigned_technician_id"
                ]
                == "TEC-APT-01"
            )
        finally:
            _delete_wo(lighting_id)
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
            Telemetry.sensor_id == "SNS-RWY-A-01-lighting_ok"
        ).delete(synchronize_session=False)
        db.commit()

        svc = TelemetryService(db)
        svc.persist_envelope(
            asset_id="RWY-A-01",
            metric_key="lighting_ok",
            envelope=TelemetryEnvelope(
                value=0.0,
                unit="0-1",
                quality="good",
                metric_key="lighting_ok",
                recorded_at=datetime.now(timezone.utc),
            ),
            utility_kind="airport",
            commit=True,
            evaluate_airport=True,
        )
        assert db.query(WorkOrder).count() == before
    finally:
        db.close()
