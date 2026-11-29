"""Stage 2 — Road operational pages integration (assets, alerts, techs, WOs)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.db.seed import seed_all
from app.db.seed.technicians_catalog import (
    COMMUNICATIONS_TECHNICIAN_IDS,
    GAS_TECHNICIAN_IDS,
    POWER_TECHNICIAN_IDS,
    ROAD_TECHNICIAN_IDS,
    WATER_TECHNICIAN_IDS,
)
from app.db.session import SessionLocal
from app.domain.enums import AlertStatus
from app.domain.models import Alert, Asset
from app.domain.repositories import WorkOrderRepository
from app.main import app
from app.utilities.road.alert_producer import sync_road_asset_alerts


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


def _pick_road_asset(client: TestClient) -> dict:
    assets = client.get("/api/assets", params={"utility": "road"}).json()
    assert assets, "Road assets must be seeded"
    segment = next(
        (a for a in assets if str(a.get("id", "")).startswith("RD-")),
        None,
    )
    return segment or assets[0]


def _pick_road_junction_asset(client: TestClient) -> dict:
    assets = client.get("/api/assets", params={"utility": "road"}).json()
    assert assets, "Road assets must be seeded"
    junction = next(
        (a for a in assets if str(a.get("id", "")).startswith("JCT-")),
        None,
    )
    assert junction is not None, "Seeded Road junction (JCT-*) assets are required"
    return junction


def _create_road_wo(
    client: TestClient,
    *,
    title: str = "Road domain WO",
    asset: dict | None = None,
) -> tuple[str, str]:
    chosen = asset or _pick_road_asset(client)
    created = client.post(
        "/api/work-orders",
        json={
            "asset_id": chosen["id"],
            "title": title,
            "priority": "high",
            "source": "manual",
            "created_by": "stage-2-road-test",
        },
    )
    assert created.status_code in {200, 201}, created.text
    body = created.json()
    assert body["utility"] == "road"
    assert body["status"] == "open"
    assert body["asset_id"] == chosen["id"]
    return body["id"], chosen["id"]


# --- Assets ----------------------------------------------------------------


def test_road_assets_visible_and_filterable(client: TestClient) -> None:
    seed_all()
    road = client.get("/api/assets", params={"utility": "road"}).json()
    assert len(road) == 8
    assert all(a["utility"] == "road" for a in road)
    ids = {a["id"] for a in road}
    assert any(i.startswith("RD-") for i in ids)
    assert any(i.startswith("JCT-") for i in ids)

    all_assets = client.get("/api/assets").json()
    road_in_all = [a for a in all_assets if a["utility"] == "road"]
    assert len(road_in_all) == 8

    water = client.get("/api/assets", params={"utility": "water"}).json()
    assert not any(a["utility"] == "road" for a in water)


# --- Alerts ----------------------------------------------------------------


def test_road_alerts_visible_filterable_and_lifecycle(client: TestClient) -> None:
    seed_all()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "RD-A-01").one()
        db.query(Alert).filter(
            Alert.utility_kind == "road", Alert.asset_id == asset.id
        ).delete(synchronize_session=False)
        db.commit()
        sync_road_asset_alerts(
            db,
            asset=asset,
            codes=["congestion_high"],
        )
        db.commit()
        open_row = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.utility_kind == "road",
                Alert.status == AlertStatus.OPEN.value,
                Alert.alert_code == "congestion_high",
            )
            .one()
        )
        alert_id = open_row.id
    finally:
        db.close()

    listed = client.get(
        "/api/alerts",
        params={"utility_kind": "road", "status": "open"},
    )
    assert listed.status_code == 200, listed.text
    body = listed.json()
    assert any(a["id"] == alert_id for a in body)
    match = next(a for a in body if a["id"] == alert_id)
    assert match["utility_kind"] == "road"
    assert match["asset_id"] == "RD-A-01"
    assert match["status"] == "open"

    other = client.get(
        "/api/alerts",
        params={"utility_kind": "water", "status": "open"},
    ).json()
    assert not any(a["id"] == alert_id for a in other)

    ack = client.patch(
        f"/api/alerts/{alert_id}/status",
        json={"status": "acknowledged", "notes": "stage-2-road-ack"},
    )
    assert ack.status_code == 200, ack.text
    assert ack.json()["status"] == "acknowledged"

    resolved = client.patch(
        f"/api/alerts/{alert_id}/status",
        json={"status": "resolved", "notes": "stage-2-road-resolved"},
    )
    assert resolved.status_code == 200, resolved.text
    assert resolved.json()["status"] == "resolved"


# --- Technicians -----------------------------------------------------------


def test_road_technicians_seeded_and_filterable(client: TestClient) -> None:
    seed_all()
    seed_all()
    body = client.get("/api/technicians").json()
    ids = {row["id"] for row in body}
    assert len(ROAD_TECHNICIAN_IDS) == 4
    for tid in ROAD_TECHNICIAN_IDS:
        assert tid in ids
    rows = [r for r in body if r["id"] in ROAD_TECHNICIAN_IDS]
    assert all(r["utility_kinds"] == ["road"] for r in rows)
    assert {r["primary_zone_id"] for r in rows} == {
        "zone-a",
        "zone-b",
        "zone-c",
        "zone-d",
    }

    road = client.get("/api/technicians", params={"utility": "road"}).json()
    road_ids = {r["id"] for r in road}
    assert set(ROAD_TECHNICIAN_IDS).issubset(road_ids)
    assert not set(WATER_TECHNICIAN_IDS) & road_ids
    assert not set(POWER_TECHNICIAN_IDS) & road_ids
    assert not set(GAS_TECHNICIAN_IDS) & road_ids
    assert not set(COMMUNICATIONS_TECHNICIAN_IDS) & road_ids
    # Multi-domain tech remains Water/Power/Gas only (Road is specialist-qualified).
    assert "TEC-M-01" not in road_ids


# --- Work orders / tasks ---------------------------------------------------


def test_road_wo_full_lifecycle_persists(client: TestClient) -> None:
    """
    Operator flow on Road asset (same transitions as Gas/Water):
    open → assigned → in_progress → completed → closed
    with re-GET after each transition.
    """
    seed_all()
    wo_id, asset_id = _create_road_wo(client, title="Stage 2 Road lifecycle WO")
    try:
        listed = client.get("/api/work-orders", params={"utility": "road"}).json()
        assert any(w["id"] == wo_id for w in listed)
        match = next(w for w in listed if w["id"] == wo_id)
        assert match["utility"] == "road"
        assert match["asset_id"] == asset_id

        water_listed = client.get(
            "/api/work-orders", params={"utility": "water"}
        ).json()
        assert not any(w["id"] == wo_id for w in water_listed)

        again = client.get(f"/api/work-orders/{wo_id}")
        assert again.status_code == 200
        assert again.json()["status"] == "open"
        assert again.json()["utility"] == "road"
        assert again.json()["asset_id"] == asset_id
        assert again.json()["assigned_technician_id"] is None

        # Water-only specialist rejected by shared qualification check.
        bad_water = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "assigned",
                "assigned_technician_id": "TEC-A-01",
                "actor": "stage-2-road-test",
            },
        )
        assert bad_water.status_code in {400, 422}, bad_water.text
        assert "qualified" in str(bad_water.json()).lower()

        # Multi-utility TEC-M-01 excludes Road — same qualification mechanism.
        multi = client.get("/api/technicians/TEC-M-01").json()
        assert "road" not in {
            str(k).lower() for k in (multi.get("utility_kinds") or [])
        }
        bad_multi = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "assigned",
                "assigned_technician_id": "TEC-M-01",
                "actor": "stage-2-road-test",
            },
        )
        assert bad_multi.status_code in {400, 422}, bad_multi.text
        detail = str(bad_multi.json()).lower()
        assert "qualified" in detail
        assert "road" in detail

        assigned = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "assigned",
                "assigned_technician_id": "TEC-R-01",
                "actor": "stage-2-road-test",
            },
        )
        assert assigned.status_code == 200, assigned.text
        got = client.get(f"/api/work-orders/{wo_id}").json()
        assert got["status"] == "assigned"
        assert got["assigned_technician_id"] == "TEC-R-01"
        assert got["utility"] == "road"
        assert got["asset_id"] == asset_id

        in_progress = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={"status": "in_progress", "actor": "stage-2-road-test"},
        )
        assert in_progress.status_code == 200, in_progress.text
        assert client.get(f"/api/work-orders/{wo_id}").json()["status"] == "in_progress"

        completed = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "completed",
                "actor": "stage-2-road-test",
                "completion_notes": "Road inspection complete (POC)",
            },
        )
        assert completed.status_code == 200, completed.text
        assert client.get(f"/api/work-orders/{wo_id}").json()["status"] == "completed"

        closed = client.patch(
            f"/api/work-orders/{wo_id}/status",
            json={
                "status": "closed",
                "actor": "stage-2-road-test",
                "verification_notes": "Operator closed",
            },
        )
        assert closed.status_code == 200, closed.text
        final = client.get(f"/api/work-orders/{wo_id}").json()
        assert final["status"] == "closed"
        assert final["utility"] == "road"
        assert final["asset_id"] == asset_id
        assert final["assigned_technician_id"] == "TEC-R-01"
    finally:
        _delete_wo(wo_id)


def test_road_junction_wo_create_and_association(client: TestClient) -> None:
    """Junction assets use the same WO contract as segments (no special handling)."""
    seed_all()
    junction = _pick_road_junction_asset(client)
    assert junction["utility"] == "road"
    assert str(junction["id"]).startswith("JCT-")

    wo_id, asset_id = _create_road_wo(
        client,
        title="Stage 2 Road junction WO",
        asset=junction,
    )
    try:
        assert asset_id == junction["id"]
        body = client.get(f"/api/work-orders/{wo_id}").json()
        assert body["utility"] == "road"
        assert body["asset_id"] == junction["id"]
        assert body["zone_id"] == junction["zone"]
        assert body["status"] == "open"

        listed = client.get("/api/work-orders", params={"utility": "road"}).json()
        assert any(
            w["id"] == wo_id and w["asset_id"] == junction["id"] for w in listed
        )
    finally:
        _delete_wo(wo_id)


def test_water_power_assets_still_filterable(client: TestClient) -> None:
    """Regression: Water/Power registry filters unchanged by Road Stage 2."""
    seed_all()
    water = client.get("/api/assets", params={"utility": "water"}).json()
    power = client.get("/api/assets", params={"utility": "power"}).json()
    assert water
    assert power
    assert all(a["utility"] == "water" for a in water)
    assert all(a["utility"] == "power" for a in power)
