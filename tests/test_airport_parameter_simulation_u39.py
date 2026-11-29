"""U3.9 — Airport parameter what-if (Digital Twin threshold projection)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.schemas.telemetry import TelemetryEnvelope
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.main import app
from app.services.parameter_simulation import (
    AIRPORT_PARAMETERS,
    list_supported_parameters,
    nominal_from_profile,
    project_parameter,
)
from app.services.telemetry_service import TelemetryService
from app.utilities.airport import health as airport_health
from app.utilities.airport.metrics import ASSET_TYPE_METRICS
from app.utilities.airport.seed_catalog import AIRPORT_ASSET_IDS


def _ensure_airport_metric(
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
        utility_kind="airport",
        evaluate_power=False,
        evaluate_gas=False,
        evaluate_communications=False,
        evaluate_road=False,
        evaluate_buildings=False,
        evaluate_renewables=False,
        evaluate_airport=False,
    )


def test_airport_parameter_catalog() -> None:
    keys = {
        p["parameter"]
        for p in list_supported_parameters("airport", set(AIRPORT_PARAMETERS))
    }
    assert keys == set(AIRPORT_PARAMETERS)
    assert keys == {
        "power_draw_kw",
        "lighting_ok",
        "fuel_level_pct",
        "fuel_system_ok",
        "space_temp_c",
        "hvac_load_pct",
        "drainage_level_pct",
        "pump_online",
    }
    assert list_supported_parameters("airport", set())[0]["available"] is False


def test_airport_per_type_catalog_availability() -> None:
    lighting = list_supported_parameters(
        "airport", set(ASSET_TYPE_METRICS["airfield_lighting"])
    )
    lighting_avail = {p["parameter"] for p in lighting if p["available"]}
    assert lighting_avail == {"power_draw_kw", "lighting_ok"}
    assert "fuel_level_pct" not in lighting_avail
    assert "pump_online" not in lighting_avail

    fuel = list_supported_parameters("airport", set(ASSET_TYPE_METRICS["fuel_farm"]))
    fuel_avail = {p["parameter"] for p in fuel if p["available"]}
    assert fuel_avail == {"power_draw_kw", "fuel_level_pct", "fuel_system_ok"}

    hvac = list_supported_parameters(
        "airport", set(ASSET_TYPE_METRICS["terminal_hvac"])
    )
    hvac_avail = {p["parameter"] for p in hvac if p["available"]}
    assert hvac_avail == {"power_draw_kw", "space_temp_c", "hvac_load_pct"}

    drain = list_supported_parameters(
        "airport", set(ASSET_TYPE_METRICS["apron_drainage"])
    )
    drain_avail = {p["parameter"] for p in drain if p["available"]}
    assert drain_avail == {"power_draw_kw", "drainage_level_pct", "pump_online"}


def test_airport_discretes_offline_unavailable() -> None:
    for param, asset_type in (
        ("lighting_ok", "airfield_lighting"),
        ("fuel_system_ok", "fuel_farm"),
        ("pump_online", "apron_drainage"),
    ):
        ok = project_parameter(
            utility_kind="airport",
            asset_type=asset_type,
            parameter=param,
            baseline_value=1.0,
            delta_percent=None,
            absolute_value=1.0,
        )
        assert ok.condition == "healthy", param

        down = project_parameter(
            utility_kind="airport",
            asset_type=asset_type,
            parameter=param,
            baseline_value=1.0,
            delta_percent=None,
            absolute_value=0.0,
        )
        assert down.condition == "unavailable", param
        assert down.potential_alert is True
        assert f"DISCRETE_OFFLINE={airport_health.DISCRETE_OFFLINE}" in down.rule_refs

        mid = project_parameter(
            utility_kind="airport",
            asset_type=asset_type,
            parameter=param,
            baseline_value=1.0,
            delta_percent=None,
            absolute_value=0.4,
        )
        assert mid.projected_value == 0.0
        assert mid.condition == "unavailable"


def test_airport_fuel_shortfall_bands() -> None:
    nominal = 70.0
    healthy = project_parameter(
        utility_kind="airport",
        asset_type="fuel_farm",
        parameter="fuel_level_pct",
        baseline_value=70.0,
        delta_percent=None,
        absolute_value=70.0,
        nominal_value=nominal,
    )
    assert healthy.condition == "healthy"

    warn = project_parameter(
        utility_kind="airport",
        asset_type="fuel_farm",
        parameter="fuel_level_pct",
        baseline_value=70.0,
        delta_percent=None,
        absolute_value=round(
            nominal * (1.0 - airport_health.FUEL_SHORTFALL_WARN), 2
        ),
        nominal_value=nominal,
    )
    assert warn.condition == "warning"

    high = project_parameter(
        utility_kind="airport",
        asset_type="fuel_farm",
        parameter="fuel_level_pct",
        baseline_value=70.0,
        delta_percent=None,
        absolute_value=round(
            nominal * (1.0 - airport_health.FUEL_SHORTFALL_HIGH), 2
        ),
        nominal_value=nominal,
    )
    assert high.condition == "high_risk"

    crit = project_parameter(
        utility_kind="airport",
        asset_type="fuel_farm",
        parameter="fuel_level_pct",
        baseline_value=70.0,
        delta_percent=None,
        absolute_value=round(
            nominal * (1.0 - airport_health.FUEL_SHORTFALL_CRITICAL), 2
        ),
        nominal_value=nominal,
    )
    assert crit.condition == "critical"
    assert crit.potential_alert is True
    assert "FUEL_SHORTFALL_CRITICAL" in "".join(crit.rule_refs)
    assert "shortfall" in crit.explanation.lower()
    assert "POC ASSUMPTION" in crit.explanation


def test_airport_hvac_and_drainage_overshoot_bands() -> None:
    hvac_nominal = 55.0
    warn = project_parameter(
        utility_kind="airport",
        asset_type="terminal_hvac",
        parameter="hvac_load_pct",
        baseline_value=55.0,
        delta_percent=None,
        absolute_value=round(hvac_nominal * (1.0 + airport_health.HVAC_OVER_WARN), 2),
        nominal_value=hvac_nominal,
    )
    assert warn.condition == "warning"
    assert "HVAC_OVER_WARN" in "".join(warn.rule_refs)
    assert "overshoot" in warn.explanation.lower()

    high = project_parameter(
        utility_kind="airport",
        asset_type="terminal_hvac",
        parameter="hvac_load_pct",
        baseline_value=55.0,
        delta_percent=None,
        absolute_value=round(hvac_nominal * (1.0 + airport_health.HVAC_OVER_HIGH), 2),
        nominal_value=hvac_nominal,
    )
    assert high.condition == "high_risk"

    crit = project_parameter(
        utility_kind="airport",
        asset_type="terminal_hvac",
        parameter="hvac_load_pct",
        baseline_value=55.0,
        delta_percent=None,
        absolute_value=round(
            hvac_nominal * (1.0 + airport_health.HVAC_OVER_CRITICAL), 2
        ),
        nominal_value=hvac_nominal,
    )
    assert crit.condition == "critical"

    drain_nominal = 35.0
    drain_crit = project_parameter(
        utility_kind="airport",
        asset_type="apron_drainage",
        parameter="drainage_level_pct",
        baseline_value=35.0,
        delta_percent=None,
        absolute_value=round(
            drain_nominal * (1.0 + airport_health.DRAIN_OVER_CRITICAL), 2
        ),
        nominal_value=drain_nominal,
    )
    assert drain_crit.condition == "critical"
    assert "DRAIN_OVER_CRITICAL" in "".join(drain_crit.rule_refs)
    assert "overshoot" in drain_crit.explanation.lower()


def test_airport_power_relative_deviation_bands() -> None:
    nominal = 25.0
    # Relative deviation — Airport power is NOT Renewables generation shortfall.
    warn = project_parameter(
        utility_kind="airport",
        asset_type="airfield_lighting",
        parameter="power_draw_kw",
        baseline_value=25.0,
        delta_percent=None,
        absolute_value=round(nominal * (1.0 + airport_health.POWER_REL_WARN), 2),
        nominal_value=nominal,
    )
    assert warn.condition == "warning"
    assert "POWER_REL_WARN" in "".join(warn.rule_refs)
    assert "relative deviation" in warn.explanation.lower()
    assert "shortfall" not in warn.explanation.lower() or "generation" not in warn.explanation.lower()

    high = project_parameter(
        utility_kind="airport",
        asset_type="airfield_lighting",
        parameter="power_draw_kw",
        baseline_value=25.0,
        delta_percent=None,
        absolute_value=round(nominal * (1.0 + airport_health.POWER_REL_HIGH), 2),
        nominal_value=nominal,
    )
    assert high.condition == "high_risk"

    crit = project_parameter(
        utility_kind="airport",
        asset_type="airfield_lighting",
        parameter="power_draw_kw",
        baseline_value=25.0,
        delta_percent=None,
        absolute_value=round(nominal * (1.0 + airport_health.POWER_REL_CRITICAL), 2),
        nominal_value=nominal,
    )
    assert crit.condition == "critical"
    assert "POWER_REL_CRITICAL" in "".join(crit.rule_refs)


def test_airport_space_temp_absolute_bands() -> None:
    warn = project_parameter(
        utility_kind="airport",
        asset_type="terminal_hvac",
        parameter="space_temp_c",
        baseline_value=24.0,
        delta_percent=None,
        absolute_value=airport_health.TEMP_WARN,
    )
    assert warn.condition == "warning"
    assert f"TEMP_WARN={airport_health.TEMP_WARN}" in warn.rule_refs

    high = project_parameter(
        utility_kind="airport",
        asset_type="terminal_hvac",
        parameter="space_temp_c",
        baseline_value=24.0,
        delta_percent=None,
        absolute_value=airport_health.TEMP_HIGH,
    )
    assert high.condition == "high_risk"

    crit = project_parameter(
        utility_kind="airport",
        asset_type="terminal_hvac",
        parameter="space_temp_c",
        baseline_value=24.0,
        delta_percent=None,
        absolute_value=airport_health.TEMP_CRITICAL,
    )
    assert crit.condition == "critical"
    assert f"TEMP_CRITICAL={airport_health.TEMP_CRITICAL}" in crit.rule_refs


def test_airport_no_baseline_unavailable() -> None:
    missing = project_parameter(
        utility_kind="airport",
        asset_type="fuel_farm",
        parameter="fuel_level_pct",
        baseline_value=None,
        delta_percent=None,
        absolute_value=50.0,
        nominal_value=70.0,
    )
    assert missing.available is False
    assert missing.condition == "UNAVAILABLE"


def test_airport_nominal_from_profile() -> None:
    assert (
        nominal_from_profile("power_draw_kw", {"nominal_power_draw_kw": 25.0}) == 25.0
    )
    assert (
        nominal_from_profile("fuel_level_pct", {"nominal_fuel_level_pct": 70.0}) == 70.0
    )
    assert (
        nominal_from_profile("hvac_load_pct", {"nominal_hvac_load_pct": 55.0}) == 55.0
    )
    assert (
        nominal_from_profile(
            "drainage_level_pct", {"nominal_drainage_level_pct": 35.0}
        )
        == 35.0
    )
    # space_temp uses absolute bands — no relative nominal key.
    assert (
        nominal_from_profile("space_temp_c", {"nominal_space_temp_c": 24.0}) is None
    )
    assert nominal_from_profile("fuel_level_pct", {}) is None


def test_airport_parameters_endpoint_and_what_if_api() -> None:
    seed_all()
    db = SessionLocal()
    try:
        _ensure_airport_metric(db, "RWY-A-01", "power_draw_kw", 25.0, unit="kW")
        _ensure_airport_metric(db, "RWY-A-01", "lighting_ok", 1.0, unit="0/1")
        _ensure_airport_metric(db, "FUEL-C-01", "power_draw_kw", 18.0, unit="kW")
        _ensure_airport_metric(db, "FUEL-C-01", "fuel_level_pct", 62.0, unit="%")
        _ensure_airport_metric(db, "FUEL-C-01", "fuel_system_ok", 1.0, unit="0/1")
        _ensure_airport_metric(db, "TRM-D-01", "power_draw_kw", 130.0, unit="kW")
        _ensure_airport_metric(db, "TRM-D-01", "space_temp_c", 25.5, unit="°C")
        _ensure_airport_metric(db, "TRM-D-01", "hvac_load_pct", 62.0, unit="%")
        _ensure_airport_metric(db, "APR-B-01", "power_draw_kw", 8.0, unit="kW")
        _ensure_airport_metric(db, "APR-B-01", "drainage_level_pct", 35.0, unit="%")
        _ensure_airport_metric(db, "APR-B-01", "pump_online", 1.0, unit="0/1")
    finally:
        db.close()

    client = TestClient(app)
    assets = client.get("/api/assets", params={"utility": "airport"}).json()
    assert len(assets) == len(AIRPORT_ASSET_IDS)

    rwy_params = client.get("/api/simulations/parameters/RWY-A-01")
    assert rwy_params.status_code == 200, rwy_params.text
    body = rwy_params.json()
    names = {p["parameter"] for p in body["parameters"]}
    assert names == set(AIRPORT_PARAMETERS)
    avail = {p["parameter"]: p["available"] for p in body["parameters"]}
    assert avail["power_draw_kw"] is True
    assert avail["lighting_ok"] is True
    assert avail["fuel_level_pct"] is False
    assert avail["pump_online"] is False
    assert "Airport" in body["disclaimer"]
    assert "airside" in body["disclaimer"].lower() or "ICAO" in body["disclaimer"]

    fuel_params = client.get("/api/simulations/parameters/FUEL-C-01").json()["parameters"]
    fuel_avail = {p["parameter"]: p["available"] for p in fuel_params}
    assert fuel_avail["fuel_level_pct"] is True
    assert fuel_avail["fuel_system_ok"] is True
    assert fuel_avail["lighting_ok"] is False

    before = next(
        a
        for a in client.get("/api/assets", params={"utility": "airport"}).json()
        if a["id"] == "RWY-A-01"
    )
    before_health = before["health"]
    before_status = before["status"]

    run = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "RWY-A-01",
            "parameter": "lighting_ok",
            "absolute_value": 0.0,
        },
    )
    assert run.status_code == 200, run.text
    result = run.json()
    assert result["physics_based"] is False
    assert result["available"] is True
    assert result["projected_condition"] == "unavailable"
    assert result["projected_value"] == 0.0
    assert "DISCRETE_OFFLINE" in "".join(result.get("rule_refs") or [])
    assert "POC ASSUMPTION" in result["explanation"]
    assert "Airport" in result["disclaimer"] or "airside" in result["disclaimer"].lower()

    fuel_crit = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "FUEL-C-01",
            "parameter": "fuel_level_pct",
            "absolute_value": round(
                62.0 * (1.0 - airport_health.FUEL_SHORTFALL_CRITICAL), 2
            ),
        },
    )
    assert fuel_crit.status_code == 200, fuel_crit.text
    assert fuel_crit.json()["projected_condition"] == "critical"
    assert "FUEL_SHORTFALL" in "".join(fuel_crit.json().get("rule_refs") or [])

    hvac_high = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "TRM-D-01",
            "parameter": "hvac_load_pct",
            "absolute_value": round(
                62.0 * (1.0 + airport_health.HVAC_OVER_HIGH), 2
            ),
        },
    )
    assert hvac_high.status_code == 200, hvac_high.text
    assert hvac_high.json()["projected_condition"] == "high_risk"

    drain_crit = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "APR-B-01",
            "parameter": "drainage_level_pct",
            "absolute_value": round(
                35.0 * (1.0 + airport_health.DRAIN_OVER_CRITICAL), 2
            ),
        },
    )
    assert drain_crit.status_code == 200, drain_crit.text
    assert drain_crit.json()["projected_condition"] == "critical"

    after = next(
        a
        for a in client.get("/api/assets", params={"utility": "airport"}).json()
        if a["id"] == "RWY-A-01"
    )
    assert after["health"] == before_health
    assert after["status"] == before_status

    bl = client.get("/api/simulations/baseline/RWY-A-01").json()
    lighting = next(m for m in bl["metrics"] if m["metric_key"] == "lighting_ok")
    assert abs(float(lighting["value"]) - 1.0) < 0.01
