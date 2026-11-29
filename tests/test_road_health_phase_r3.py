"""Phase R3 — Road rule-based health / condition assessment."""

from __future__ import annotations

from app.api.schemas.telemetry import TelemetryEnvelope
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.domain.models import Asset
from app.services.road_service import RoadService
from app.services.telemetry_service import TelemetryService
from app.utilities.road import health as road_health


def _healthy_segment_metrics() -> dict[str, float]:
    return {
        "avg_speed_kmh": 48.0,
        "traffic_volume_vph": 900.0,
        "congestion_index": 0.25,
        "surface_condition_index": 88.0,
        "lane_availability": 1.0,
    }


def test_healthy_road_segment() -> None:
    result = road_health.evaluate_asset_condition(
        asset_id="RD-A-01",
        zone_id="zone-a",
        asset_type="road_segment",
        metrics=_healthy_segment_metrics(),
    )
    assert result.condition == "healthy"
    assert result.alert_codes == []
    assert result.health_score > 85.0


def test_healthy_junction_lane_only() -> None:
    result = road_health.evaluate_asset_condition(
        asset_id="JCT-A-01",
        zone_id="zone-a",
        asset_type="junction",
        metrics={"lane_availability": 1.0, "avg_speed_kmh": 5.0},
    )
    # avg_speed is not applicable to junction — ignored even if present.
    assert result.condition == "healthy"
    assert result.alert_codes == []
    assert all(e.metric_key == "lane_availability" for e in result.evidence)


def test_congestion_warning_high_risk_critical() -> None:
    base = _healthy_segment_metrics()
    warn = road_health.evaluate_alerts({**base, "congestion_index": 0.55}, asset_type="road_segment")
    high = road_health.evaluate_alerts({**base, "congestion_index": 0.75}, asset_type="road_segment")
    crit = road_health.evaluate_alerts({**base, "congestion_index": 0.90}, asset_type="road_segment")
    assert "congestion_elevated" in warn
    assert "congestion_high" in high
    assert "congestion_critical" in crit
    assert road_health.condition_from_alerts(warn, has_telemetry=True) == "warning"
    assert road_health.condition_from_alerts(high, has_telemetry=True) == "high_risk"
    assert road_health.condition_from_alerts(crit, has_telemetry=True) == "critical"


def test_avg_speed_warning_high_risk_critical() -> None:
    base = _healthy_segment_metrics()
    warn = road_health.evaluate_alerts({**base, "avg_speed_kmh": 35.0}, asset_type="road_segment")
    high = road_health.evaluate_alerts({**base, "avg_speed_kmh": 20.0}, asset_type="road_segment")
    crit = road_health.evaluate_alerts({**base, "avg_speed_kmh": 10.0}, asset_type="road_segment")
    assert "avg_speed_elevated" in warn
    assert "avg_speed_high" in high
    assert "avg_speed_critical" in crit


def test_surface_condition_warning_high_risk_critical() -> None:
    base = _healthy_segment_metrics()
    warn = road_health.evaluate_alerts(
        {**base, "surface_condition_index": 60.0}, asset_type="road_segment"
    )
    high = road_health.evaluate_alerts(
        {**base, "surface_condition_index": 40.0}, asset_type="road_segment"
    )
    crit = road_health.evaluate_alerts(
        {**base, "surface_condition_index": 25.0}, asset_type="road_segment"
    )
    assert "surface_condition_elevated" in warn
    assert "surface_condition_high" in high
    assert "surface_condition_critical" in crit


def test_lane_availability_warning_high_risk_critical() -> None:
    warn = road_health.evaluate_alerts({"lane_availability": 0.70}, asset_type="junction")
    high = road_health.evaluate_alerts({"lane_availability": 0.50}, asset_type="junction")
    crit = road_health.evaluate_alerts({"lane_availability": 0.30}, asset_type="junction")
    assert "lane_availability_elevated" in warn
    assert "lane_availability_high" in high
    assert "lane_availability_critical" in crit


def test_traffic_volume_never_triggers_alerts() -> None:
    codes = road_health.evaluate_alerts(
        {
            "avg_speed_kmh": 48.0,
            "traffic_volume_vph": 50_000.0,
            "congestion_index": 0.20,
            "surface_condition_index": 90.0,
            "lane_availability": 1.0,
        },
        asset_type="road_segment",
    )
    assert codes == []
    assert not any("traffic_volume" in c for c in codes)


def test_unavailable_without_telemetry() -> None:
    result = road_health.evaluate_asset_condition(
        asset_id="RD-A-01",
        zone_id="zone-a",
        asset_type="road_segment",
        metrics={},
        previous_health=95.0,
    )
    assert result.condition == "unavailable"
    assert result.alert_codes == []
    assert result.health_score == 95.0


def test_traffic_volume_only_is_unavailable() -> None:
    """Contextual volume alone must not count as usable health telemetry."""
    result = road_health.evaluate_asset_condition(
        asset_id="RD-A-01",
        zone_id="zone-a",
        asset_type="road_segment",
        metrics={"traffic_volume_vph": 12_000.0},
        previous_health=92.0,
    )
    assert result.condition == "unavailable"
    assert result.alert_codes == []
    assert result.health_score == 92.0
    assert any(e.metric_key == "traffic_volume_vph" for e in result.evidence)


def test_traffic_volume_plus_congestion_evaluates_congestion() -> None:
    result = road_health.evaluate_asset_condition(
        asset_id="RD-A-01",
        zone_id="zone-a",
        asset_type="road_segment",
        metrics={
            "traffic_volume_vph": 12_000.0,
            "congestion_index": 0.80,
        },
    )
    assert result.condition == "high_risk"
    assert "congestion_high" in result.alert_codes
    assert not any("traffic_volume" in c for c in result.alert_codes)


def test_traffic_volume_plus_speed_evaluates_speed() -> None:
    result = road_health.evaluate_asset_condition(
        asset_id="RD-A-01",
        zone_id="zone-a",
        asset_type="road_segment",
        metrics={
            "traffic_volume_vph": 12_000.0,
            "avg_speed_kmh": 8.0,
        },
    )
    assert result.condition == "critical"
    assert "avg_speed_critical" in result.alert_codes
    assert not any("traffic_volume" in c for c in result.alert_codes)


def test_health_score_worsens_as_congestion_rises() -> None:
    mild = road_health.weighted_health(
        {"congestion_index": 0.40}, asset_type="road_segment"
    )
    warn = road_health.weighted_health(
        {"congestion_index": 0.60}, asset_type="road_segment"
    )
    high = road_health.weighted_health(
        {"congestion_index": 0.80}, asset_type="road_segment"
    )
    crit = road_health.weighted_health(
        {"congestion_index": 0.95}, asset_type="road_segment"
    )
    assert mild > warn > high > crit


def test_health_score_worsens_as_speed_falls() -> None:
    healthy = road_health.weighted_health(
        {"avg_speed_kmh": 50.0}, asset_type="road_segment"
    )
    warn = road_health.weighted_health(
        {"avg_speed_kmh": 30.0}, asset_type="road_segment"
    )
    high = road_health.weighted_health(
        {"avg_speed_kmh": 15.0}, asset_type="road_segment"
    )
    crit = road_health.weighted_health(
        {"avg_speed_kmh": 5.0}, asset_type="road_segment"
    )
    assert healthy > warn > high > crit


def test_junction_ignores_segment_only_findings() -> None:
    codes = road_health.evaluate_alerts(
        {
            "lane_availability": 1.0,
            "congestion_index": 0.95,
            "avg_speed_kmh": 5.0,
            "surface_condition_index": 10.0,
        },
        asset_type="junction",
    )
    assert codes == []


def test_status_mapping_warning_to_degraded() -> None:
    assert road_health.status_from_condition("warning", current="operational") == "degraded"
    assert road_health.status_from_condition("high_risk", current="operational") == "degraded"
    assert road_health.status_from_condition("critical", current="operational") == "degraded"
    assert road_health.status_from_condition("healthy", current="operational") == "operational"
    assert road_health.status_from_condition("unavailable", current="operational") == "operational"
    assert road_health.status_from_condition("critical", current="maintenance") == "maintenance"


def test_road_service_preserves_maintenance_status() -> None:
    seed_all()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "RD-A-01").one()
        asset.status = "maintenance"
        db.flush()

        stressed = {**_healthy_segment_metrics(), "congestion_index": 0.95}
        svc = TelemetryService(db)
        for metric_key, value in stressed.items():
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
        db.refresh(asset)

        assert asset.status == "maintenance"
        assert asset.profile.get("condition") == "critical"
        assert "congestion_critical" in (asset.profile.get("condition_alert_codes") or [])
    finally:
        db.close()


def test_service_evaluate_persists_condition_profile() -> None:
    seed_all()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "RD-A-01").one()
        profile = dict(asset.profile or {})
        profile.update(_healthy_segment_metrics())
        profile["congestion_index"] = 0.80
        asset.profile = profile
        db.flush()

        svc = TelemetryService(db)
        for metric_key, value in {
            **_healthy_segment_metrics(),
            "congestion_index": 0.80,
        }.items():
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
        db.refresh(asset)

        assert asset.profile.get("condition") == "high_risk"
        assert "congestion_high" in (asset.profile.get("condition_alert_codes") or [])
        assert asset.status == "degraded"
        assert asset.profile.get("assessment_kind") == "rule_based_condition_assessment"
    finally:
        db.close()


def test_evaluate_road_false_skips_condition() -> None:
    seed_all()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "RD-B-01").one()
        before_condition = (asset.profile or {}).get("condition")
        TelemetryService(db).persist_envelope(
            asset_id=asset.id,
            metric_key="avg_speed_kmh",
            envelope=TelemetryEnvelope(
                value=8.0,
                unit="km/h",
                quality="good",
                metric_key="avg_speed_kmh",
            ),
            utility_kind="road",
            commit=True,
            evaluate_road=False,
        )
        db.refresh(asset)
        assert asset.profile.get("avg_speed_kmh") == 8.0
        assert asset.profile.get("condition") == before_condition
    finally:
        db.close()


def test_telemetry_updates_profile_and_evaluates() -> None:
    seed_all()
    db = SessionLocal()
    try:
        asset = db.query(Asset).filter(Asset.id == "RD-C-01").one()
        TelemetryService(db).persist_envelope(
            asset_id=asset.id,
            metric_key="lane_availability",
            envelope=TelemetryEnvelope(
                value=0.25,
                unit="0-1",
                quality="good",
                metric_key="lane_availability",
            ),
            utility_kind="road",
            commit=True,
            evaluate_road=True,
        )
        db.refresh(asset)
        assert asset.profile.get("lane_availability") == 0.25
        assert "lane_availability_critical" in (asset.profile.get("condition_alert_codes") or [])
        assert asset.profile.get("condition") == "critical"
    finally:
        db.close()
