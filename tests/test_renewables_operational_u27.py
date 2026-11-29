"""U2.7 — Renewables technicians + seed work orders (human-initiated assign path)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.api.schemas.telemetry import TelemetryEnvelope
from app.db.seed import seed_all
from app.db.seed.technicians_catalog import (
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


def test_renewables_technicians_seeded_and_filterable(client: TestClient) -> None:
    seed_all()
    seed_all()
    body = client.get("/api/technicians").json()
    ids = {row["id"] for row in body}
    assert len(RENEWABLES_TECHNICIAN_IDS) == 4
    assert RENEWABLES_TECHNICIAN_IDS == (
        "TEC-REN-01",
        "TEC-REN-02",
        "TEC-REN-03",
        "TEC-REN-04",
    )
    for tid in RENEWABLES_TECHNICIAN_IDS:
        assert tid in ids
    rows = [r for r in body if r["id"] in RENEWABLES_TECHNICIAN_IDS]
    assert all(r["utility_kinds"] == ["renewables"] for r in rows)
    assert {r["primary_zone_id"] for r in rows} == {
        "zone-a",
        "zone-b",
        "zone-c",
        "zone-d",
    }
    # Mix availability: 3 available / 1 on_task (Buildings parity).
    avail = {r["id"]: r["availability"] for r in rows}
    assert avail["TEC-REN-03"] == "on_task"
    assert sum(1 for v in avail.values() if v == "available") == 3

    renewables = client.get("/api/technicians", params={"utility": "renewables"}).json()
    renewables_ids = {r["id"] for r in renewables}
    assert set(RENEWABLES_TECHNICIAN_IDS).issubset(renewables_ids)
    assert not set(WATER_TECHNICIAN_IDS) & renewables_ids
    assert not set(POWER_TECHNICIAN_IDS) & renewables_ids
    assert not set(GAS_TECHNICIAN_IDS) & renewables_ids
    assert not set(COMMUNICATIONS_TECHNICIAN_IDS) & renewables_ids
    assert not set(ROAD_TECHNICIAN_IDS) & renewables_ids
    assert not set(BUILDINGS_TECHNICIAN_IDS) & renewables_ids
    # Multi-domain tech remains Water/Power/Gas only (Renewables specialist-only).
    assert "TEC-M-01" not in renewables_ids
    # Water still owns legacy TEC-B-01 — not Renewables.
    assert "TEC-B-01" not in renewables_ids


def test_renewables_seed_work_orders_present(client: TestClient) -> None:
    seed_all()
    seed_all()
    listed = client.get("/api/work-orders", params={"utility": "renewables"}).json()
    by_id = {w["id"]: w for w in listed}
    assert "WO-SEED-008" in by_id
    assert "WO-SEED-009" in by_id

    wo8 = by_id["WO-SEED-008"]
    assert wo8["asset_id"] == "INV-C-01"
    assert wo8["utility"] == "renewables"
    assert wo8["status"] == "open"
    assert wo8["assigned_technician_id"] is None
    assert wo8["priority"] == "high"

    wo9 = by_id["WO-SEED-009"]
    assert wo9["asset_id"] == "SOL-A-01"
    assert wo9["utility"] == "renewables"
    assert wo9["status"] == "open"
    assert wo9["assigned_technician_id"] is None
    assert wo9["priority"] == "medium"


def test_renewables_seed_idempotent_counts() -> None:
    first = seed_all()
    second = seed_all()
    assert first["technicians"] == len(TECHNICIANS)
    assert second["technicians"] == len(TECHNICIANS)
    assert first["work_orders"] == len(WORK_ORDERS)
    assert second["work_orders"] == len(WORK_ORDERS)
    assert len(WORK_ORDERS) == 13
    assert len(RENEWABLES_TECHNICIAN_IDS) == 4


def test_renewables_wo_assign_rejects_multi_accepts_specialist(
    client: TestClient,
) -> None:
    seed_all()
    created = client.post(
        "/api/work-orders",
        json={
            "asset_id": "INV-C-01",
            "title": "U2.7 Renewables assign path WO",
            "priority": "high",
            "source": "manual",
            "created_by": "u27-renewables-test",
        },
    )
    assert created.status_code in {200, 201}, created.text
    wo_id = created.json()["id"]
    try:
        assert created.json()["utility"] == "renewables"
        assert created.json()["status"] == "open"
        assert created.json()["assigned_technician_id"] is None

        multi = client.get("/api/technicians/TEC-M-01").json()
        assert "renewables" not in {
            str(k).lower() for k in (multi.get("utility_kinds") or [])
        }
        bad_multi = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "assigned",
                "assigned_technician_id": "TEC-M-01",
                "actor": "u27-renewables-test",
            },
        )
        assert bad_multi.status_code in {400, 422}, bad_multi.text
        detail = str(bad_multi.json()).lower()
        assert "qualified" in detail
        assert "renewables" in detail

        # Water legacy TEC-B-01 is water-only — not Renewables.
        bad_water = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "assigned",
                "assigned_technician_id": "TEC-B-01",
                "actor": "u27-renewables-test",
            },
        )
        assert bad_water.status_code in {400, 422}, bad_water.text
        assert "qualified" in str(bad_water.json()).lower()

        assigned = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "assigned",
                "assigned_technician_id": "TEC-REN-01",
                "actor": "u27-renewables-test",
            },
        )
        assert assigned.status_code == 200, assigned.text
        got = client.get(f"/api/work-orders/{wo_id}").json()
        assert got["status"] == "assigned"
        assert got["assigned_technician_id"] == "TEC-REN-01"
        assert got["utility"] == "renewables"
        assert got["asset_id"] == "INV-C-01"

        # Solar asset also accepts Renewables specialist.
        solar = client.post(
            "/api/work-orders",
            json={
                "asset_id": "SOL-A-01",
                "title": "U2.7 Solar assign WO",
                "priority": "medium",
                "source": "manual",
                "created_by": "u27-renewables-test",
            },
        )
        assert solar.status_code in {200, 201}, solar.text
        solar_id = solar.json()["id"]
        try:
            ok = client.patch(
                f"/api/work-orders/{solar_id}/status",
                json={
                    "status": "assigned",
                    "assigned_technician_id": "TEC-REN-02",
                    "actor": "u27-renewables-test",
                },
            )
            assert ok.status_code == 200, ok.text
            assert (
                client.get(f"/api/work-orders/{solar_id}").json()[
                    "assigned_technician_id"
                ]
                == "TEC-REN-02"
            )
        finally:
            _delete_wo(solar_id)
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
            Telemetry.sensor_id == "SNS-INV-A-01-inverter_online"
        ).delete(synchronize_session=False)
        db.commit()

        svc = TelemetryService(db)
        svc.persist_envelope(
            asset_id="INV-A-01",
            metric_key="inverter_online",
            envelope=TelemetryEnvelope(
                value=0.0,
                unit="0-1",
                quality="good",
                metric_key="inverter_online",
                recorded_at=datetime.now(timezone.utc),
            ),
            utility_kind="renewables",
            commit=True,
            evaluate_renewables=True,
        )
        assert db.query(WorkOrder).count() == before
    finally:
        db.close()
