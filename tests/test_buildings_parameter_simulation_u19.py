"""U1.9 — Buildings parameter what-if (Digital Twin threshold projection)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.schemas.telemetry import TelemetryEnvelope
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.main import app
from app.services.parameter_simulation import (
    BUILDINGS_PARAMETERS,
    list_supported_parameters,
    nominal_from_profile,
    project_parameter,
)
from app.services.telemetry_service import TelemetryService
from app.utilities.buildings import health as buildings_health
from app.utilities.buildings.metrics import ASSET_TYPE_METRICS
from app.utilities.buildings.seed_catalog import BUILDINGS_ASSET_IDS


def _ensure_buildings_metric(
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
        utility_kind="buildings",
        evaluate_power=False,
        evaluate_gas=False,
        evaluate_communications=False,
        evaluate_road=False,
        evaluate_buildings=False,
    )


def test_buildings_parameter_catalog() -> None:
    keys = {
        p["parameter"]
        for p in list_supported_parameters("buildings", set(BUILDINGS_PARAMETERS))
    }
    assert keys == set(BUILDINGS_PARAMETERS)
    assert keys == {
        "space_temp_c",
        "hvac_load_pct",
        "power_draw_kw",
        "fire_panel_ok",
        "service_up",
    }
    assert list_supported_parameters("buildings", set())[0]["available"] is False


def test_buildings_per_type_catalog_availability() -> None:
    hvac = list_supported_parameters(
        "buildings", set(ASSET_TYPE_METRICS["hvac_plant"])
    )
    hvac_avail = {p["parameter"] for p in hvac if p["available"]}
    assert hvac_avail == {"space_temp_c", "hvac_load_pct", "power_draw_kw"}
    assert {p["parameter"] for p in hvac if not p["available"]} == {
        "fire_panel_ok",
        "service_up",
    }

    fire = list_supported_parameters(
        "buildings", set(ASSET_TYPE_METRICS["fire_system"])
    )
    fire_avail = {p["parameter"] for p in fire if p["available"]}
    assert fire_avail == {"fire_panel_ok", "power_draw_kw"}


def test_buildings_space_temp_band_crossings() -> None:
    healthy = project_parameter(
        utility_kind="buildings",
        asset_type="hvac_plant",
        parameter="space_temp_c",
        baseline_value=24.0,
        delta_percent=None,
        absolute_value=24.0,
    )
    assert healthy.available
    assert healthy.condition == "healthy"
    assert "TEMP_WARN" in "".join(healthy.rule_refs)

    warn = project_parameter(
        utility_kind="buildings",
        asset_type="hvac_plant",
        parameter="space_temp_c",
        baseline_value=24.0,
        delta_percent=None,
        absolute_value=buildings_health.TEMP_WARN,
    )
    assert warn.condition == "warning"

    high = project_parameter(
        utility_kind="buildings",
        asset_type="hvac_plant",
        parameter="space_temp_c",
        baseline_value=24.0,
        delta_percent=None,
        absolute_value=buildings_health.TEMP_HIGH,
    )
    assert high.condition == "high_risk"

    crit = project_parameter(
        utility_kind="buildings",
        asset_type="hvac_plant",
        parameter="space_temp_c",
        baseline_value=24.0,
        delta_percent=None,
        absolute_value=buildings_health.TEMP_CRITICAL,
    )
    assert crit.condition == "critical"
    assert crit.potential_alert is True
    assert "POC ASSUMPTION" in crit.explanation


def test_buildings_hvac_load_band_crossings() -> None:
    warn = project_parameter(
        utility_kind="buildings",
        asset_type="hvac_plant",
        parameter="hvac_load_pct",
        baseline_value=60.0,
        delta_percent=None,
        absolute_value=buildings_health.LOAD_WARN,
    )
    assert warn.condition == "warning"
    assert f"LOAD_WARN={buildings_health.LOAD_WARN}" in warn.rule_refs

    high = project_parameter(
        utility_kind="buildings",
        asset_type="hvac_plant",
        parameter="hvac_load_pct",
        baseline_value=60.0,
        delta_percent=None,
        absolute_value=buildings_health.LOAD_HIGH,
    )
    assert high.condition == "high_risk"

    crit = project_parameter(
        utility_kind="buildings",
        asset_type="hvac_plant",
        parameter="hvac_load_pct",
        baseline_value=60.0,
        delta_percent=None,
        absolute_value=buildings_health.LOAD_CRITICAL,
    )
    assert crit.condition == "critical"

    # 60 * (1 + 0.7) = 102 → clamp 100 → still critical
    over = project_parameter(
        utility_kind="buildings",
        asset_type="hvac_plant",
        parameter="hvac_load_pct",
        baseline_value=60.0,
        delta_percent=70.0,
        absolute_value=None,
    )
    assert abs(over.projected_value - 100.0) < 0.01
    assert over.condition == "critical"
    assert "clamped" in over.explanation


def test_buildings_power_draw_relative_bands() -> None:
    nominal = 50.0
    healthy = project_parameter(
        utility_kind="buildings",
        asset_type="hvac_plant",
        parameter="power_draw_kw",
        baseline_value=50.0,
        delta_percent=None,
        absolute_value=50.0,
        nominal_value=nominal,
    )
    assert healthy.condition == "healthy"

    warn = project_parameter(
        utility_kind="buildings",
        asset_type="hvac_plant",
        parameter="power_draw_kw",
        baseline_value=50.0,
        delta_percent=None,
        absolute_value=round(nominal * (1.0 + buildings_health.POWER_REL_WARN), 2),
        nominal_value=nominal,
    )
    assert warn.condition == "warning"

    high = project_parameter(
        utility_kind="buildings",
        asset_type="hvac_plant",
        parameter="power_draw_kw",
        baseline_value=50.0,
        delta_percent=None,
        absolute_value=round(nominal * (1.0 + buildings_health.POWER_REL_HIGH), 2),
        nominal_value=nominal,
    )
    assert high.condition == "high_risk"

    crit = project_parameter(
        utility_kind="buildings",
        asset_type="hvac_plant",
        parameter="power_draw_kw",
        baseline_value=50.0,
        delta_percent=None,
        absolute_value=round(nominal * (1.0 + buildings_health.POWER_REL_CRITICAL), 2),
        nominal_value=nominal,
    )
    assert crit.condition == "critical"
    assert "POWER_REL_CRITICAL" in "".join(crit.rule_refs)


def test_buildings_fire_panel_fault_critical() -> None:
    ok = project_parameter(
        utility_kind="buildings",
        asset_type="fire_system",
        parameter="fire_panel_ok",
        baseline_value=1.0,
        delta_percent=None,
        absolute_value=1.0,
    )
    assert ok.condition == "healthy"

    fault = project_parameter(
        utility_kind="buildings",
        asset_type="fire_system",
        parameter="fire_panel_ok",
        baseline_value=1.0,
        delta_percent=None,
        absolute_value=0.0,
    )
    assert fault.condition == "critical"
    assert fault.potential_alert is True
    assert f"FIRE_PANEL_FAULT={buildings_health.FIRE_PANEL_FAULT}" in fault.rule_refs

    # Mid values clamp to discrete 0/1
    mid = project_parameter(
        utility_kind="buildings",
        asset_type="fire_system",
        parameter="fire_panel_ok",
        baseline_value=1.0,
        delta_percent=None,
        absolute_value=0.4,
    )
    assert mid.projected_value == 0.0
    assert mid.condition == "critical"


def test_buildings_service_down_unavailable() -> None:
    ok = project_parameter(
        utility_kind="buildings",
        asset_type="utility_block",
        parameter="service_up",
        baseline_value=1.0,
        delta_percent=None,
        absolute_value=1.0,
    )
    assert ok.condition == "healthy"

    down = project_parameter(
        utility_kind="buildings",
        asset_type="utility_block",
        parameter="service_up",
        baseline_value=1.0,
        delta_percent=None,
        absolute_value=0.0,
    )
    assert down.condition == "unavailable"
    assert f"SERVICE_DOWN={buildings_health.SERVICE_DOWN}" in down.rule_refs


def test_buildings_delta_percent_formula() -> None:
    # 70 * (1 + 0.2) = 84 → LOAD_WARN band
    proj = project_parameter(
        utility_kind="buildings",
        asset_type="hvac_plant",
        parameter="hvac_load_pct",
        baseline_value=70.0,
        delta_percent=20.0,
        absolute_value=None,
    )
    assert abs(proj.projected_value - 84.0) < 0.01
    assert proj.condition == "warning"


def test_buildings_nominal_from_profile() -> None:
    assert (
        nominal_from_profile("power_draw_kw", {"nominal_power_draw_kw": 42.5}) == 42.5
    )
    assert nominal_from_profile("space_temp_c", {"nominal_space_temp_c": 22.0}) is None
    assert nominal_from_profile("power_draw_kw", {}) is None


def test_buildings_parameters_endpoint_and_what_if_api() -> None:
    seed_all()
    db = SessionLocal()
    try:
        _ensure_buildings_metric(db, "HVAC-C-01", "space_temp_c", 24.0, unit="°C")
        _ensure_buildings_metric(db, "HVAC-C-01", "hvac_load_pct", 62.0, unit="%")
        _ensure_buildings_metric(db, "HVAC-C-01", "power_draw_kw", 48.0, unit="kW")
        _ensure_buildings_metric(db, "FIRE-A-01", "fire_panel_ok", 1.0, unit="0/1")
        _ensure_buildings_metric(db, "FIRE-A-01", "power_draw_kw", 2.5, unit="kW")
    finally:
        db.close()

    client = TestClient(app)
    assets = client.get("/api/assets", params={"utility": "buildings"}).json()
    assert len(assets) == len(BUILDINGS_ASSET_IDS)

    params = client.get("/api/simulations/parameters/HVAC-C-01")
    assert params.status_code == 200, params.text
    body = params.json()
    names = {p["parameter"] for p in body["parameters"]}
    assert names == set(BUILDINGS_PARAMETERS)
    avail = {p["parameter"]: p["available"] for p in body["parameters"]}
    assert avail["space_temp_c"] is True
    assert avail["hvac_load_pct"] is True
    assert avail["power_draw_kw"] is True
    assert avail["fire_panel_ok"] is False
    assert avail["service_up"] is False
    assert "Buildings" in body["disclaimer"]

    fire_params = client.get("/api/simulations/parameters/FIRE-A-01").json()["parameters"]
    fire_avail = {p["parameter"]: p["available"] for p in fire_params}
    assert fire_avail["fire_panel_ok"] is True
    assert fire_avail["power_draw_kw"] is True
    assert fire_avail["hvac_load_pct"] is False

    before = next(a for a in client.get("/api/assets", params={"utility": "buildings"}).json() if a["id"] == "HVAC-C-01")
    before_health = before["health"]
    before_status = before["status"]

    run = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "HVAC-C-01",
            "parameter": "hvac_load_pct",
            "absolute_value": buildings_health.LOAD_CRITICAL,
        },
    )
    assert run.status_code == 200, run.text
    result = run.json()
    assert result["physics_based"] is False
    assert result["available"] is True
    assert result["projected_condition"] == "critical"
    assert abs(result["baseline_value"] - 62.0) < 0.01
    assert "LOAD_CRITICAL" in "".join(result.get("rule_refs") or []) or "LOAD_CRITICAL" in result[
        "explanation"
    ]
    assert "POC ASSUMPTION" in result["explanation"]
    assert "Buildings" in result["disclaimer"] or "BMS" in result["disclaimer"]

    fire_run = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "FIRE-A-01",
            "parameter": "fire_panel_ok",
            "absolute_value": 0.0,
        },
    )
    assert fire_run.status_code == 200, fire_run.text
    fire_body = fire_run.json()
    assert fire_body["available"] is True
    assert fire_body["projected_condition"] == "critical"
    assert fire_body["projected_value"] == 0.0

    # Unsupported for HVAC type with no baseline for that key
    bad = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "HVAC-C-01",
            "parameter": "fire_panel_ok",
            "absolute_value": 0.0,
        },
    )
    assert bad.status_code == 200, bad.text
    assert bad.json()["available"] is False

    after = next(
        a
        for a in client.get("/api/assets", params={"utility": "buildings"}).json()
        if a["id"] == "HVAC-C-01"
    )
    assert after["health"] == before_health
    assert after["status"] == before_status

    bl2 = client.get("/api/simulations/baseline/HVAC-C-01").json()
    load = next(m for m in bl2["metrics"] if m["metric_key"] == "hvac_load_pct")
    assert abs(float(load["value"]) - 62.0) < 0.01
