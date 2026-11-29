"""Road parameter what-if — Digital Twin using Road health bands."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.schemas.telemetry import TelemetryEnvelope
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.main import app
from app.services.parameter_simulation import (
    ROAD_PARAMETERS,
    list_supported_parameters,
    project_parameter,
)
from app.services.telemetry_service import TelemetryService
from app.utilities.road import health as road_health
from app.utilities.road.seed_catalog import ROAD_ASSET_IDS


def _ensure_road_metric(
    db,
    asset_id: str,
    metric_key: str,
    value: float,
    *,
    unit: str = "",
) -> None:
    TelemetryService(db).persist_envelope(
        asset_id=asset_id,
        metric_key=metric_key,
        envelope=TelemetryEnvelope(
            value=value,
            unit=unit,
            quality="good",
            metric_key=metric_key,
        ),
        utility_kind="road",
        evaluate_power=False,
        evaluate_gas=False,
        evaluate_communications=False,
        evaluate_road=False,
    )


def test_road_parameter_catalog() -> None:
    keys = {
        p["parameter"] for p in list_supported_parameters("road", set(ROAD_PARAMETERS))
    }
    assert keys == set(ROAD_PARAMETERS)
    assert "traffic_volume_vph" not in keys
    assert list_supported_parameters("road", set())[0]["available"] is False


def test_road_segment_vs_junction_catalog_availability() -> None:
    """Catalog lists all ROAD_PARAMETERS; availability is baseline ∩ catalog."""
    segment_metrics = {
        "congestion_index",
        "avg_speed_kmh",
        "surface_condition_index",
        "lane_availability",
        "traffic_volume_vph",  # present in telemetry but not a twin parameter
    }
    segment = list_supported_parameters("road", segment_metrics)
    available = {p["parameter"] for p in segment if p["available"]}
    assert available == set(ROAD_PARAMETERS)
    assert all(p["parameter"] != "traffic_volume_vph" for p in segment)

    junction = list_supported_parameters("road", {"lane_availability"})
    j_avail = {p["parameter"] for p in junction if p["available"]}
    j_unavail = {p["parameter"] for p in junction if not p["available"]}
    assert j_avail == {"lane_availability"}
    assert j_unavail == {
        "congestion_index",
        "avg_speed_kmh",
        "surface_condition_index",
    }


def test_road_congestion_increase_and_decrease() -> None:
    # Healthy baseline below warn
    healthy = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="congestion_index",
        baseline_value=0.40,
        delta_percent=None,
        absolute_value=0.40,
    )
    assert healthy.available
    assert healthy.condition == "healthy"

    warn = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="congestion_index",
        baseline_value=0.40,
        delta_percent=None,
        absolute_value=road_health.CONGESTION_WARN,
    )
    assert warn.condition == "warning"

    high = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="congestion_index",
        baseline_value=0.40,
        delta_percent=None,
        absolute_value=road_health.CONGESTION_HIGH,
    )
    assert high.condition == "high_risk"

    crit = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="congestion_index",
        baseline_value=0.40,
        delta_percent=None,
        absolute_value=road_health.CONGESTION_CRITICAL,
    )
    assert crit.condition == "critical"
    assert crit.potential_alert is True

    # Increasing congestion must not improve condition relative to baseline path
    worse = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="congestion_index",
        baseline_value=0.50,
        delta_percent=80.0,  # 0.50 → 0.90
        absolute_value=None,
    )
    assert abs(worse.projected_value - 0.90) < 0.01
    assert worse.condition == "critical"

    # Decreasing congestion from critical → healthier
    improve = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="congestion_index",
        baseline_value=0.95,
        delta_percent=-60.0,  # 0.95 → 0.38
        absolute_value=None,
    )
    assert improve.projected_value < road_health.CONGESTION_WARN
    assert improve.condition == "healthy"


def test_road_speed_reduction_and_increase() -> None:
    healthy = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="avg_speed_kmh",
        baseline_value=50.0,
        delta_percent=None,
        absolute_value=50.0,
    )
    assert healthy.condition == "healthy"

    warn = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="avg_speed_kmh",
        baseline_value=50.0,
        delta_percent=None,
        absolute_value=road_health.SPEED_WARN,
    )
    assert warn.condition == "warning"

    high = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="avg_speed_kmh",
        baseline_value=50.0,
        delta_percent=None,
        absolute_value=road_health.SPEED_HIGH,
    )
    assert high.condition == "high_risk"

    crit = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="avg_speed_kmh",
        baseline_value=50.0,
        delta_percent=None,
        absolute_value=road_health.SPEED_CRITICAL,
    )
    assert crit.condition == "critical"

    # Reducing speed worsens; formula check 50 * (1 - 0.8) = 10
    drop = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="avg_speed_kmh",
        baseline_value=50.0,
        delta_percent=-80.0,
        absolute_value=None,
    )
    assert abs(drop.projected_value - 10.0) < 0.01
    assert drop.condition == "critical"

    restore = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="avg_speed_kmh",
        baseline_value=8.0,
        delta_percent=400.0,  # 8 → 40
        absolute_value=None,
    )
    assert restore.projected_value > road_health.SPEED_WARN
    assert restore.condition == "healthy"


def test_road_surface_degradation_and_improvement() -> None:
    warn = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="surface_condition_index",
        baseline_value=80.0,
        delta_percent=None,
        absolute_value=road_health.SURFACE_WARN,
    )
    assert warn.condition == "warning"

    high = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="surface_condition_index",
        baseline_value=80.0,
        delta_percent=None,
        absolute_value=road_health.SURFACE_HIGH,
    )
    assert high.condition == "high_risk"

    crit = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="surface_condition_index",
        baseline_value=80.0,
        delta_percent=None,
        absolute_value=road_health.SURFACE_CRITICAL,
    )
    assert crit.condition == "critical"

    # 80 * (1 - 0.75) = 20 → critical
    degrade = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="surface_condition_index",
        baseline_value=80.0,
        delta_percent=-75.0,
        absolute_value=None,
    )
    assert abs(degrade.projected_value - 20.0) < 0.01
    assert degrade.condition == "critical"


def test_road_lane_availability_segment_and_junction() -> None:
    for asset_type in ("road_segment", "junction"):
        healthy = project_parameter(
            utility_kind="road",
            asset_type=asset_type,
            parameter="lane_availability",
            baseline_value=1.0,
            delta_percent=None,
            absolute_value=0.95,
        )
        assert healthy.condition == "healthy", asset_type

        warn = project_parameter(
            utility_kind="road",
            asset_type=asset_type,
            parameter="lane_availability",
            baseline_value=1.0,
            delta_percent=None,
            absolute_value=road_health.LANE_WARN,
        )
        assert warn.condition == "warning", asset_type

        high = project_parameter(
            utility_kind="road",
            asset_type=asset_type,
            parameter="lane_availability",
            baseline_value=1.0,
            delta_percent=None,
            absolute_value=road_health.LANE_HIGH,
        )
        assert high.condition == "high_risk", asset_type

        crit = project_parameter(
            utility_kind="road",
            asset_type=asset_type,
            parameter="lane_availability",
            baseline_value=1.0,
            delta_percent=None,
            absolute_value=road_health.LANE_CRITICAL,
        )
        assert crit.condition == "critical", asset_type

    # 1.0 * (1 - 0.8) = 0.2 → critical
    cut = project_parameter(
        utility_kind="road",
        asset_type="junction",
        parameter="lane_availability",
        baseline_value=1.0,
        delta_percent=-80.0,
        absolute_value=None,
    )
    assert abs(cut.projected_value - 0.2) < 0.01
    assert cut.condition == "critical"


def test_road_boundary_clamping() -> None:
    over = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="congestion_index",
        baseline_value=0.8,
        delta_percent=100.0,  # 1.6 → clamp 1.0 → critical
        absolute_value=None,
    )
    assert over.available
    assert abs(over.projected_value - 1.0) < 0.01
    assert over.condition == "critical"
    assert "clamped" in over.explanation

    speed_neg = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="avg_speed_kmh",
        baseline_value=20.0,
        delta_percent=-150.0,  # -10 → clamp 0 → critical
        absolute_value=None,
    )
    assert abs(speed_neg.projected_value - 0.0) < 0.01
    assert speed_neg.condition == "critical"

    surface_over = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="surface_condition_index",
        baseline_value=80.0,
        delta_percent=50.0,  # 120 → clamp 100 → healthy
        absolute_value=None,
    )
    assert abs(surface_over.projected_value - 100.0) < 0.01
    assert surface_over.condition == "healthy"


def test_road_missing_baseline_and_unsupported_params() -> None:
    missing = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="congestion_index",
        baseline_value=None,
        delta_percent=10.0,
        absolute_value=None,
    )
    assert missing.available is False
    assert "no live baseline" in missing.explanation.lower()

    volume = project_parameter(
        utility_kind="road",
        asset_type="road_segment",
        parameter="traffic_volume_vph",
        baseline_value=1200.0,
        delta_percent=50.0,
        absolute_value=None,
    )
    assert volume.available is False
    assert "not supported for Road" in volume.explanation

    # Volume alone must never drive health via evaluate_alerts
    alerts = road_health.evaluate_alerts(
        {"traffic_volume_vph": 99999.0},
        asset_type="road_segment",
    )
    assert alerts == []
    assert (
        road_health.condition_from_alerts(alerts, has_telemetry=False) == "unavailable"
    )


def test_road_unsupported_utility_still_rejected() -> None:
    proj = project_parameter(
        utility_kind="telecom",
        asset_type="tower",
        parameter="congestion_index",
        baseline_value=0.5,
        delta_percent=10.0,
        absolute_value=None,
    )
    assert proj.available is False


def test_road_parameters_endpoint_baseline_and_what_if_api() -> None:
    seed_all()
    db = SessionLocal()
    try:
        # Segment: full health metrics (+ contextual volume)
        _ensure_road_metric(db, "RD-A-01", "avg_speed_kmh", 48.0, unit="km/h")
        _ensure_road_metric(db, "RD-A-01", "traffic_volume_vph", 900.0, unit="vehicles/hour")
        _ensure_road_metric(db, "RD-A-01", "congestion_index", 0.35, unit="0-1")
        _ensure_road_metric(db, "RD-A-01", "surface_condition_index", 78.0, unit="0-100")
        _ensure_road_metric(db, "RD-A-01", "lane_availability", 1.0, unit="0-1")
        # Junction: lane only
        _ensure_road_metric(db, "JCT-A-01", "lane_availability", 0.95, unit="0-1")
    finally:
        db.close()

    client = TestClient(app)
    assets = client.get("/api/assets", params={"utility": "road"}).json()
    assert len(assets) == len(ROAD_ASSET_IDS)
    segment = next(a for a in assets if a["id"] == "RD-A-01")
    junction = next(a for a in assets if a["id"] == "JCT-A-01")

    params = client.get(f"/api/simulations/parameters/{segment['id']}")
    assert params.status_code == 200, params.text
    body = params.json()
    names = {p["parameter"] for p in body["parameters"]}
    assert names == set(ROAD_PARAMETERS)
    assert "traffic_volume_vph" not in names
    assert all(p["available"] for p in body["parameters"])
    assert "Road" in body["disclaimer"]

    j_params = client.get(f"/api/simulations/parameters/{junction['id']}").json()["parameters"]
    j_map = {p["parameter"]: p["available"] for p in j_params}
    assert j_map["lane_availability"] is True
    assert j_map["congestion_index"] is False
    assert j_map["avg_speed_kmh"] is False
    assert j_map["surface_condition_index"] is False

    # Other utility catalogs unchanged
    water = client.get("/api/assets", params={"utility": "water"}).json()[0]
    water_params = client.get(f"/api/simulations/parameters/{water['id']}").json()["parameters"]
    assert {p["parameter"] for p in water_params} == {
        "pressure",
        "tank_level",
        "reservoir_level",
        "flow_rate",
        "pump_speed",
    }

    baseline = client.get(f"/api/simulations/baseline/{segment['id']}")
    assert baseline.status_code == 200, baseline.text
    bl = baseline.json()
    assert bl["utility"] == "road"
    metric_keys = {m["metric_key"] for m in bl["metrics"]}
    assert "congestion_index" in metric_keys
    assert "traffic_volume_vph" in metric_keys  # contextual in baseline

    # Capture health before what-if — must not mutate
    before_assets = client.get("/api/assets", params={"utility": "road"}).json()
    before_health = next(a["health"] for a in before_assets if a["id"] == "RD-A-01")
    before_status = next(a["status"] for a in before_assets if a["id"] == "RD-A-01")

    run = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "RD-A-01",
            "parameter": "congestion_index",
            "absolute_value": road_health.CONGESTION_CRITICAL,
        },
    )
    assert run.status_code == 200, run.text
    result = run.json()
    assert result["physics_based"] is False
    assert result["available"] is True
    assert result["projected_condition"] == "critical"
    assert result["baseline_value"] is not None
    assert abs(result["baseline_value"] - 0.35) < 0.01
    assert "Road" in result["disclaimer"] or "traffic" in result["disclaimer"].lower()
    assert "dependencies" in result
    impact = result.get("dependency_impact")
    if impact is not None:
        assert impact.get("hypothetical") is True
        assert impact.get("mutates_operational_state") is False

    # Junction lane cut
    j_run = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "JCT-A-01",
            "parameter": "lane_availability",
            "delta_percent": -80,
        },
    )
    assert j_run.status_code == 200, j_run.text
    j_body = j_run.json()
    assert j_body["available"] is True
    assert abs(j_body["projected_value"] - 0.19) < 0.02  # 0.95 * 0.2
    assert j_body["projected_condition"] == "critical"

    # Unsupported junction metric with no baseline
    bad = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "JCT-A-01",
            "parameter": "congestion_index",
            "delta_percent": 20,
        },
    )
    assert bad.status_code == 200, bad.text
    assert bad.json()["available"] is False

    # Volume is not a supported Road twin parameter even with baseline
    vol = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "RD-A-01",
            "parameter": "traffic_volume_vph",
            "delta_percent": 50,
        },
    )
    assert vol.status_code == 200, vol.text
    assert vol.json()["available"] is False

    after_assets = client.get("/api/assets", params={"utility": "road"}).json()
    after = next(a for a in after_assets if a["id"] == "RD-A-01")
    assert after["health"] == before_health
    assert after["status"] == before_status

    # Live baseline telemetry unchanged
    bl2 = client.get(f"/api/simulations/baseline/{segment['id']}").json()
    cong = next(m for m in bl2["metrics"] if m["metric_key"] == "congestion_index")
    assert abs(float(cong["value"]) - 0.35) < 0.01


def test_water_power_gas_communications_projection_regression() -> None:
    """Existing W/P/G/Comm projectors remain intact after Road addition."""
    water = project_parameter(
        utility_kind="water",
        asset_type="pump",
        parameter="pressure",
        baseline_value=3.0,
        delta_percent=None,
        absolute_value=1.0,
    )
    assert water.available
    assert water.condition in {"HEALTHY", "STABLE", "AT RISK", "CRITICAL"}

    power = project_parameter(
        utility_kind="power",
        asset_type="transformer",
        parameter="load_pct",
        baseline_value=70.0,
        delta_percent=10.0,
        absolute_value=None,
    )
    assert power.available
    assert power.condition in {"HEALTHY", "STABLE", "AT RISK", "CRITICAL"}

    gas = project_parameter(
        utility_kind="gas",
        asset_type="gas_compressor",
        parameter="compressor_load_pct",
        baseline_value=70.0,
        delta_percent=15.0,
        absolute_value=None,
    )
    assert gas.available
    assert gas.condition in {"HEALTHY", "STABLE", "AT RISK", "CRITICAL"}

    from app.utilities.communications import health as communications_health

    comm = project_parameter(
        utility_kind="communications",
        asset_type="edge_pop",
        parameter="packet_loss_pct",
        baseline_value=0.2,
        delta_percent=None,
        absolute_value=communications_health.LOSS_CRITICAL,
    )
    assert comm.available
    assert comm.condition == "critical"
