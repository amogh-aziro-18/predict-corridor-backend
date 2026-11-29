"""Phase R3 — Road alerts (set-diff sync via AlertService)."""

from __future__ import annotations

from app.api.schemas.telemetry import TelemetryEnvelope
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.enums import AlertStatus
from app.domain.models import Alert, Asset
from app.domain.repositories import AlertRepository
from app.services.road_service import RoadService
from app.services.telemetry_service import TelemetryService
from app.utilities.road.alert_producer import (
    known_road_alert_codes,
    sync_road_asset_alerts,
)


def _seed() -> None:
    seed_all()


def _clear_road_alerts(db, asset_id: str | None = None) -> None:
    q = db.query(Alert).filter(Alert.utility_kind == "road")
    if asset_id:
        q = q.filter(Alert.asset_id == asset_id)
    for row in q.all():
        AlertRepository(db).delete(row)
    db.commit()


def test_known_road_alert_codes_cover_threshold_findings() -> None:
    codes = known_road_alert_codes()
    assert "congestion_elevated" in codes
    assert "avg_speed_critical" in codes
    assert "surface_condition_high" in codes
    assert "lane_availability_elevated" in codes
    assert not any("traffic_volume" in c for c in codes)


def test_qualifying_finding_creates_alert() -> None:
    _seed()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "RD-A-01").one()
        _clear_road_alerts(db, asset.id)
        sync_road_asset_alerts(
            db, asset=asset, codes=["congestion_elevated", "avg_speed_elevated"]
        )
        db.commit()
        open_alerts = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.utility_kind == "road",
                Alert.status == AlertStatus.OPEN.value,
            )
            .all()
        )
        assert {a.alert_code for a in open_alerts} == {
            "congestion_elevated",
            "avg_speed_elevated",
        }
        assert all(a.source == "telemetry" for a in open_alerts)
        assert all(a.scope == "asset" for a in open_alerts)
        assert all(a.severity == "medium" for a in open_alerts)
    finally:
        db.close()


def test_cleared_finding_resolves_alert() -> None:
    _seed()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "RD-B-01").one()
        _clear_road_alerts(db, asset.id)
        sync_road_asset_alerts(db, asset=asset, codes=["congestion_high"])
        db.commit()
        open_before = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.alert_code == "congestion_high",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
        )
        assert open_before == 1

        sync_road_asset_alerts(db, asset=asset, codes=[])
        db.commit()
        still_open = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.alert_code == "congestion_high",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
        )
        resolved = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.alert_code == "congestion_high",
                Alert.status == AlertStatus.RESOLVED.value,
            )
            .count()
        )
        assert still_open == 0
        assert resolved == 1
    finally:
        db.close()


def test_idempotent_sync_does_not_duplicate() -> None:
    _seed()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "JCT-A-01").one()
        _clear_road_alerts(db, asset.id)
        codes = ["lane_availability_critical"]
        sync_road_asset_alerts(db, asset=asset, codes=codes)
        sync_road_asset_alerts(db, asset=asset, codes=codes)
        db.commit()
        rows = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.alert_code == "lane_availability_critical",
                Alert.status == AlertStatus.OPEN.value,
            )
            .all()
        )
        assert len(rows) == 1
        assert rows[0].severity == "critical"
    finally:
        db.close()


def test_evaluate_condition_creates_and_clears_alerts() -> None:
    _seed()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "RD-D-01").one()
        _clear_road_alerts(db, asset.id)

        svc = TelemetryService(db)
        healthy = {
            "avg_speed_kmh": 48.0,
            "traffic_volume_vph": 900.0,
            "congestion_index": 0.20,
            "surface_condition_index": 88.0,
            "lane_availability": 1.0,
        }
        stressed = {**healthy, "avg_speed_kmh": 8.0}

        for metric_key, value in stressed.items():
            for _ in range(2):
                svc.persist_envelope(
                    asset_id=asset.id,
                    metric_key=metric_key,
                    envelope=TelemetryEnvelope(
                        value=float(value),
                        unit="",
                        quality="good",
                        metric_key=metric_key,
                    ),
                    utility_kind="road",
                    commit=False,
                    evaluate_road=False,
                )
        RoadService(db).evaluate_condition(asset.id)
        db.commit()

        open_codes = {
            a.alert_code
            for a in db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.utility_kind == "road",
                Alert.status == AlertStatus.OPEN.value,
            )
            .all()
        }
        assert "avg_speed_critical" in open_codes

        for metric_key, value in healthy.items():
            for _ in range(2):
                svc.persist_envelope(
                    asset_id=asset.id,
                    metric_key=metric_key,
                    envelope=TelemetryEnvelope(
                        value=float(value),
                        unit="",
                        quality="good",
                        metric_key=metric_key,
                    ),
                    utility_kind="road",
                    commit=False,
                    evaluate_road=False,
                )
        RoadService(db).evaluate_condition(asset.id)
        db.commit()

        still_open = (
            db.query(Alert)
            .filter(
                Alert.asset_id == asset.id,
                Alert.utility_kind == "road",
                Alert.status == AlertStatus.OPEN.value,
            )
            .count()
        )
        assert still_open == 0
    finally:
        db.close()
