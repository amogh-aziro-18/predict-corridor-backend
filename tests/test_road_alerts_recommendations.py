"""Stage 6 — Road operational recommendations (rule-based OI, not forecast / PdM)."""

from __future__ import annotations

from app.api.schemas.telemetry import TelemetryEnvelope
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Asset, Sensor, Telemetry, WorkOrder
from app.services.operational_intelligence_service import OperationalIntelligenceService
from app.services.recommendation_service import (
    RecommendationService,
    _infer_recommendation_source,
)
from app.services.road_service import RoadService
from app.services.telemetry_service import TelemetryService
from app.utilities.road import health as road_health

_UNITS = {
    "avg_speed_kmh": "km/h",
    "traffic_volume_vph": "vehicles/hour",
    "congestion_index": "0-1",
    "surface_condition_index": "0-100",
    "lane_availability": "0-1",
}

_SEGMENT_HEALTHY = {
    "avg_speed_kmh": 50.0,
    "traffic_volume_vph": 900.0,
    "congestion_index": 0.30,
    "surface_condition_index": 80.0,
    "lane_availability": 1.0,
}


def _seed() -> None:
    seed_all()


def _set_road_and_evaluate(
    db,
    *,
    asset_id: str,
    metrics: dict[str, float],
) -> Asset:
    asset = db.query(Asset).filter(Asset.id == asset_id).one()
    profile = dict(asset.profile or {})
    profile.update(metrics)
    asset.profile = profile
    db.flush()

    svc = TelemetryService(db)
    for metric_key, value in metrics.items():
        for _ in range(3):
            svc.persist_envelope(
                asset_id=asset_id,
                metric_key=metric_key,
                envelope=TelemetryEnvelope(
                    value=float(value),
                    unit=_UNITS.get(metric_key, ""),
                    quality="good",
                    metric_key=metric_key,
                ),
                utility_kind="road",
                commit=False,
                evaluate_road=False,
            )
    RoadService(db).evaluate_condition(asset_id)
    db.commit()
    db.refresh(asset)
    return asset


def _oi_for_asset(db, asset_id: str) -> list:
    return [
        d
        for d in OperationalIntelligenceService(db).generate(
            scenario_key="normal", scenario_intensity=0.0
        )
        if d.affected_asset == asset_id and d.rule_code.startswith("road_")
    ]


def test_oi_road_critical_condition() -> None:
    _seed()
    db = SessionLocal()
    try:
        metrics = dict(_SEGMENT_HEALTHY)
        metrics["congestion_index"] = road_health.CONGESTION_CRITICAL
        asset = _set_road_and_evaluate(db, asset_id="RD-A-01", metrics=metrics)
        assert "congestion_critical" in (asset.profile or {}).get(
            "condition_alert_codes", []
        )
        drafts = _oi_for_asset(db, "RD-A-01")
        assert len(drafts) == 1
        chosen = drafts[0]
        assert chosen.rule_code == "road_critical_condition"
        assert chosen.priority == "critical"
        assert chosen.severity == "critical"
        assert chosen.confidence == 0.90
        assert "RD-A-01" in chosen.recommendation
        assert "Utility=Road" in chosen.description
    finally:
        db.close()


def test_oi_road_congestion_high_and_elevated() -> None:
    _seed()
    db = SessionLocal()
    try:
        high_metrics = dict(_SEGMENT_HEALTHY)
        high_metrics["congestion_index"] = road_health.CONGESTION_HIGH
        _set_road_and_evaluate(db, asset_id="RD-B-01", metrics=high_metrics)
        high = _oi_for_asset(db, "RD-B-01")
        assert len(high) == 1
        assert high[0].rule_code == "road_congestion_elevated"
        assert high[0].priority == "high"
        assert high[0].severity == "high"

        elev_metrics = dict(_SEGMENT_HEALTHY)
        elev_metrics["congestion_index"] = road_health.CONGESTION_WARN
        _set_road_and_evaluate(db, asset_id="RD-C-01", metrics=elev_metrics)
        elev = _oi_for_asset(db, "RD-C-01")
        assert len(elev) == 1
        assert elev[0].rule_code == "road_congestion_elevated"
        assert elev[0].priority == "medium"
        assert elev[0].severity == "medium"
    finally:
        db.close()


def test_oi_road_speed_degraded() -> None:
    _seed()
    db = SessionLocal()
    try:
        metrics = dict(_SEGMENT_HEALTHY)
        metrics["avg_speed_kmh"] = road_health.SPEED_HIGH
        _set_road_and_evaluate(db, asset_id="RD-A-01", metrics=metrics)
        drafts = _oi_for_asset(db, "RD-A-01")
        assert len(drafts) == 1
        assert drafts[0].rule_code == "road_speed_degraded"
        assert drafts[0].priority == "high"

        elev = dict(_SEGMENT_HEALTHY)
        elev["avg_speed_kmh"] = road_health.SPEED_WARN
        _set_road_and_evaluate(db, asset_id="RD-D-01", metrics=elev)
        elev_drafts = _oi_for_asset(db, "RD-D-01")
        assert elev_drafts[0].rule_code == "road_speed_degraded"
        assert elev_drafts[0].priority == "medium"
    finally:
        db.close()


def test_oi_road_surface_degraded() -> None:
    _seed()
    db = SessionLocal()
    try:
        metrics = dict(_SEGMENT_HEALTHY)
        metrics["surface_condition_index"] = road_health.SURFACE_HIGH
        _set_road_and_evaluate(db, asset_id="RD-B-01", metrics=metrics)
        drafts = _oi_for_asset(db, "RD-B-01")
        assert len(drafts) == 1
        assert drafts[0].rule_code == "road_surface_degraded"
        assert drafts[0].priority == "high"
        assert "pavement" in drafts[0].recommendation.lower()
    finally:
        db.close()


def test_oi_road_lane_capacity_segment_and_junction() -> None:
    _seed()
    db = SessionLocal()
    try:
        seg = dict(_SEGMENT_HEALTHY)
        seg["lane_availability"] = road_health.LANE_HIGH
        _set_road_and_evaluate(db, asset_id="RD-C-01", metrics=seg)
        seg_drafts = _oi_for_asset(db, "RD-C-01")
        assert len(seg_drafts) == 1
        assert seg_drafts[0].rule_code == "road_lane_capacity_reduced"
        assert seg_drafts[0].priority == "high"

        _set_road_and_evaluate(
            db,
            asset_id="JCT-A-01",
            metrics={"lane_availability": road_health.LANE_WARN},
        )
        jct = _oi_for_asset(db, "JCT-A-01")
        assert len(jct) == 1
        assert jct[0].rule_code == "road_lane_capacity_reduced"
        assert jct[0].priority == "medium"
        assert jct[0].affected_asset == "JCT-A-01"
    finally:
        db.close()


def test_oi_junction_does_not_get_segment_only_rules() -> None:
    """Junction telemetry is lane-only; congestion/speed/surface must not appear."""
    _seed()
    db = SessionLocal()
    try:
        # Even if caller persists segment metrics on a junction, health filters by type.
        _set_road_and_evaluate(
            db,
            asset_id="JCT-B-01",
            metrics={
                "lane_availability": 0.95,
                "congestion_index": road_health.CONGESTION_CRITICAL,
                "avg_speed_kmh": 5.0,
                "surface_condition_index": 10.0,
            },
        )
        asset = db.query(Asset).filter(Asset.id == "JCT-B-01").one()
        codes = list((asset.profile or {}).get("condition_alert_codes") or [])
        assert "congestion_critical" not in codes
        assert "avg_speed_critical" not in codes
        assert "surface_condition_critical" not in codes
        drafts = _oi_for_asset(db, "JCT-B-01")
        assert drafts == []
    finally:
        db.close()


def test_oi_traffic_volume_alone_does_not_generate() -> None:
    _seed()
    db = SessionLocal()
    try:
        # Isolate volume-only telemetry so leftover seed metrics cannot drive findings.
        sensor_ids = [
            s.id for s in db.query(Sensor).filter(Sensor.asset_id == "RD-A-01").all()
        ]
        if sensor_ids:
            db.query(Telemetry).filter(Telemetry.sensor_id.in_(sensor_ids)).delete(
                synchronize_session=False
            )
            db.commit()
        _set_road_and_evaluate(
            db,
            asset_id="RD-A-01",
            metrics={"traffic_volume_vph": 99999.0},
        )
        asset = db.query(Asset).filter(Asset.id == "RD-A-01").one()
        codes = list((asset.profile or {}).get("condition_alert_codes") or [])
        assert codes == []
        # Health findings ignore volume; OI must not mint a draft from volume alone.
        assert (
            road_health.evaluate_alerts(
                {"traffic_volume_vph": 99999.0}, asset_type="road_segment"
            )
            == []
        )
        drafts = _oi_for_asset(db, "RD-A-01")
        assert drafts == []
    finally:
        db.close()


def test_oi_healthy_segment_no_recommendation() -> None:
    _seed()
    db = SessionLocal()
    try:
        _set_road_and_evaluate(db, asset_id="RD-A-01", metrics=dict(_SEGMENT_HEALTHY))
        assert _oi_for_asset(db, "RD-A-01") == []
    finally:
        db.close()


def test_oi_one_primary_recommendation_per_asset() -> None:
    _seed()
    db = SessionLocal()
    try:
        metrics = dict(_SEGMENT_HEALTHY)
        metrics["congestion_index"] = road_health.CONGESTION_HIGH
        metrics["avg_speed_kmh"] = road_health.SPEED_HIGH
        metrics["surface_condition_index"] = road_health.SURFACE_HIGH
        _set_road_and_evaluate(db, asset_id="RD-A-01", metrics=metrics)
        drafts = _oi_for_asset(db, "RD-A-01")
        assert len(drafts) == 1
        # Congestion precedes speed/surface in the elif cascade.
        assert drafts[0].rule_code == "road_congestion_elevated"
    finally:
        db.close()


def test_oi_road_condition_warning_catch_all() -> None:
    """Catch-all branch for leftover finding codes not covered by specific rules."""
    _seed()
    db = SessionLocal()
    try:
        oi = OperationalIntelligenceService(db)
        drafts = oi._road_telemetry_rules(
            asset_id="RD-A-01",
            asset_name="Demo Segment",
            zone_id="zone-a",
            asset_type="road_segment",
            metrics=dict(_SEGMENT_HEALTHY),
            alerts=["legacy_road_watch"],
            health=80.0,
            condition="warning",
        )
        assert len(drafts) == 1
        assert drafts[0].rule_code == "road_condition_warning"
        assert drafts[0].priority == "medium"
        assert "monitoring" in drafts[0].recommendation.lower()
    finally:
        db.close()


def test_oi_source_stable_id_no_auto_work_order() -> None:
    _seed()
    db = SessionLocal()
    try:
        before_wo = db.query(WorkOrder).count()
        metrics = dict(_SEGMENT_HEALTHY)
        metrics["congestion_index"] = road_health.CONGESTION_CRITICAL
        _set_road_and_evaluate(db, asset_id="RD-C-01", metrics=metrics)

        drafts = _oi_for_asset(db, "RD-C-01")
        assert drafts
        chosen = drafts[0]
        assert _infer_recommendation_source(chosen.rule_code) == "telemetry"
        assert chosen.affected_asset == "RD-C-01"
        assert chosen.affected_zone == "zone-c"

        sid1 = OperationalIntelligenceService.stable_id(
            chosen.rule_code, chosen.affected_asset
        )
        sid2 = OperationalIntelligenceService.stable_id(
            chosen.rule_code, chosen.affected_asset
        )
        assert sid1 == sid2
        assert sid1.startswith("rec-")

        keys = [f"{d.rule_code}:{d.affected_asset}" for d in drafts]
        assert len(keys) == len(set(keys))

        recs = RecommendationService(db).list_recommendations()
        road_recs = [r for r in recs if (r.rule_code or "").startswith("road_")]
        assert any(r.affected_asset == "RD-C-01" for r in road_recs)
        matched = next(r for r in road_recs if r.affected_asset == "RD-C-01")
        assert matched.source == "telemetry"
        assert matched.id == sid1
        assert db.query(WorkOrder).count() == before_wo
    finally:
        db.close()


def test_oi_utility_display_includes_road() -> None:
    assert OperationalIntelligenceService._utility_display("road") == "Road"


def test_infer_recommendation_source_road_prefix() -> None:
    assert _infer_recommendation_source("road_critical_condition") == "telemetry"
    assert _infer_recommendation_source("road_congestion_elevated") == "telemetry"
    assert _infer_recommendation_source("communications_link_outage") == "telemetry"
    assert _infer_recommendation_source("gas_critical_condition") == "telemetry"
