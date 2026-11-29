"""U2.9 — Renewables parameter what-if (Digital Twin threshold projection)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.schemas.telemetry import TelemetryEnvelope
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.main import app
from app.services.parameter_simulation import (
    RENEWABLES_PARAMETERS,
    list_supported_parameters,
    nominal_from_profile,
    project_parameter,
)
from app.services.telemetry_service import TelemetryService
from app.utilities.renewables import health as renewables_health
from app.utilities.renewables.metrics import ASSET_TYPE_METRICS
from app.utilities.renewables.seed_catalog import RENEWABLES_ASSET_IDS


def _ensure_renewables_metric(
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
        utility_kind="renewables",
        evaluate_power=False,
        evaluate_gas=False,
        evaluate_communications=False,
        evaluate_road=False,
        evaluate_buildings=False,
        evaluate_renewables=False,
    )


def test_renewables_parameter_catalog() -> None:
    keys = {
        p["parameter"]
        for p in list_supported_parameters("renewables", set(RENEWABLES_PARAMETERS))
    }
    assert keys == set(RENEWABLES_PARAMETERS)
    assert keys == {
        "active_power_kw",
        "energy_today_kwh",
        "solar_irradiance_wm2",
        "wind_speed_ms",
        "inverter_efficiency_pct",
        "inverter_online",
    }
    assert list_supported_parameters("renewables", set())[0]["available"] is False


def test_renewables_per_type_catalog_availability() -> None:
    solar = list_supported_parameters(
        "renewables", set(ASSET_TYPE_METRICS["solar_array"])
    )
    solar_avail = {p["parameter"] for p in solar if p["available"]}
    assert solar_avail == {
        "active_power_kw",
        "energy_today_kwh",
        "solar_irradiance_wm2",
    }
    assert "wind_speed_ms" not in solar_avail
    assert "inverter_online" not in solar_avail

    wind = list_supported_parameters(
        "renewables", set(ASSET_TYPE_METRICS["wind_turbine"])
    )
    wind_avail = {p["parameter"] for p in wind if p["available"]}
    assert wind_avail == {
        "active_power_kw",
        "energy_today_kwh",
        "wind_speed_ms",
    }
    assert "solar_irradiance_wm2" not in wind_avail

    inv = list_supported_parameters(
        "renewables", set(ASSET_TYPE_METRICS["inverter_station"])
    )
    inv_avail = {p["parameter"] for p in inv if p["available"]}
    assert inv_avail == {
        "active_power_kw",
        "inverter_efficiency_pct",
        "inverter_online",
    }


def test_renewables_inverter_offline_unavailable() -> None:
    ok = project_parameter(
        utility_kind="renewables",
        asset_type="inverter_station",
        parameter="inverter_online",
        baseline_value=1.0,
        delta_percent=None,
        absolute_value=1.0,
    )
    assert ok.condition == "healthy"

    down = project_parameter(
        utility_kind="renewables",
        asset_type="inverter_station",
        parameter="inverter_online",
        baseline_value=1.0,
        delta_percent=None,
        absolute_value=0.0,
    )
    assert down.condition == "unavailable"
    assert down.potential_alert is True
    assert f"INVERTER_OFFLINE={renewables_health.INVERTER_OFFLINE}" in down.rule_refs

    mid = project_parameter(
        utility_kind="renewables",
        asset_type="inverter_station",
        parameter="inverter_online",
        baseline_value=1.0,
        delta_percent=None,
        absolute_value=0.4,
    )
    assert mid.projected_value == 0.0
    assert mid.condition == "unavailable"


def test_renewables_active_power_shortfall_bands() -> None:
    nominal = 250.0
    healthy = project_parameter(
        utility_kind="renewables",
        asset_type="solar_array",
        parameter="active_power_kw",
        baseline_value=250.0,
        delta_percent=None,
        absolute_value=250.0,
        nominal_value=nominal,
    )
    assert healthy.condition == "healthy"

    warn = project_parameter(
        utility_kind="renewables",
        asset_type="solar_array",
        parameter="active_power_kw",
        baseline_value=250.0,
        delta_percent=None,
        absolute_value=round(nominal * (1.0 - renewables_health.POWER_SHORTFALL_WARN), 2),
        nominal_value=nominal,
    )
    assert warn.condition == "warning"

    high = project_parameter(
        utility_kind="renewables",
        asset_type="solar_array",
        parameter="active_power_kw",
        baseline_value=250.0,
        delta_percent=None,
        absolute_value=round(nominal * (1.0 - renewables_health.POWER_SHORTFALL_HIGH), 2),
        nominal_value=nominal,
    )
    assert high.condition == "high_risk"

    crit = project_parameter(
        utility_kind="renewables",
        asset_type="solar_array",
        parameter="active_power_kw",
        baseline_value=250.0,
        delta_percent=None,
        absolute_value=round(
            nominal * (1.0 - renewables_health.POWER_SHORTFALL_CRITICAL), 2
        ),
        nominal_value=nominal,
    )
    assert crit.condition == "critical"
    assert crit.potential_alert is True
    assert "POWER_SHORTFALL_CRITICAL" in "".join(crit.rule_refs)
    assert "POC ASSUMPTION" in crit.explanation


def test_renewables_efficiency_drop_bands() -> None:
    nominal = 96.0
    warn = project_parameter(
        utility_kind="renewables",
        asset_type="inverter_station",
        parameter="inverter_efficiency_pct",
        baseline_value=96.0,
        delta_percent=None,
        absolute_value=nominal - renewables_health.EFF_DROP_WARN,
        nominal_value=nominal,
    )
    assert warn.condition == "warning"
    assert f"EFF_DROP_WARN={renewables_health.EFF_DROP_WARN}" in warn.rule_refs

    high = project_parameter(
        utility_kind="renewables",
        asset_type="inverter_station",
        parameter="inverter_efficiency_pct",
        baseline_value=96.0,
        delta_percent=None,
        absolute_value=nominal - renewables_health.EFF_DROP_HIGH,
        nominal_value=nominal,
    )
    assert high.condition == "high_risk"

    crit = project_parameter(
        utility_kind="renewables",
        asset_type="inverter_station",
        parameter="inverter_efficiency_pct",
        baseline_value=96.0,
        delta_percent=None,
        absolute_value=nominal - renewables_health.EFF_DROP_CRITICAL,
        nominal_value=nominal,
    )
    assert crit.condition == "critical"


def test_renewables_energy_today_does_not_force_critical() -> None:
    proj = project_parameter(
        utility_kind="renewables",
        asset_type="solar_array",
        parameter="energy_today_kwh",
        baseline_value=1200.0,
        delta_percent=None,
        absolute_value=10.0,
    )
    assert proj.available
    assert proj.condition == "healthy"
    assert "does **not** drive harsh" in proj.explanation or "does not drive harsh" in proj.explanation.lower()


def test_renewables_no_baseline_unavailable() -> None:
    missing = project_parameter(
        utility_kind="renewables",
        asset_type="solar_array",
        parameter="active_power_kw",
        baseline_value=None,
        delta_percent=None,
        absolute_value=100.0,
        nominal_value=250.0,
    )
    assert missing.available is False
    assert missing.condition == "UNAVAILABLE"


def test_renewables_nominal_from_profile() -> None:
    assert (
        nominal_from_profile(
            "active_power_kw", {"nominal_active_power_kw": 250.0}
        )
        == 250.0
    )
    assert (
        nominal_from_profile(
            "inverter_efficiency_pct", {"nominal_inverter_efficiency_pct": 96.0}
        )
        == 96.0
    )
    assert nominal_from_profile("solar_irradiance_wm2", {"nominal_solar_irradiance_wm2": 800.0}) is None
    assert nominal_from_profile("active_power_kw", {}) is None


def test_renewables_parameters_endpoint_and_what_if_api() -> None:
    seed_all()
    db = SessionLocal()
    try:
        _ensure_renewables_metric(db, "INV-C-01", "active_power_kw", 720.0, unit="kW")
        _ensure_renewables_metric(
            db, "INV-C-01", "inverter_efficiency_pct", 94.5, unit="%"
        )
        _ensure_renewables_metric(db, "INV-C-01", "inverter_online", 1.0, unit="0/1")
        _ensure_renewables_metric(db, "SOL-A-01", "active_power_kw", 250.0, unit="kW")
        _ensure_renewables_metric(db, "SOL-A-01", "energy_today_kwh", 1200.0, unit="kWh")
        _ensure_renewables_metric(
            db, "SOL-A-01", "solar_irradiance_wm2", 800.0, unit="W/m²"
        )
        _ensure_renewables_metric(db, "WT-A-01", "active_power_kw", 500.0, unit="kW")
        _ensure_renewables_metric(db, "WT-A-01", "energy_today_kwh", 2400.0, unit="kWh")
        _ensure_renewables_metric(db, "WT-A-01", "wind_speed_ms", 8.0, unit="m/s")
    finally:
        db.close()

    client = TestClient(app)
    assets = client.get("/api/assets", params={"utility": "renewables"}).json()
    assert len(assets) == len(RENEWABLES_ASSET_IDS)

    inv_params = client.get("/api/simulations/parameters/INV-C-01")
    assert inv_params.status_code == 200, inv_params.text
    body = inv_params.json()
    names = {p["parameter"] for p in body["parameters"]}
    assert names == set(RENEWABLES_PARAMETERS)
    avail = {p["parameter"]: p["available"] for p in body["parameters"]}
    assert avail["active_power_kw"] is True
    assert avail["inverter_efficiency_pct"] is True
    assert avail["inverter_online"] is True
    assert avail["solar_irradiance_wm2"] is False
    assert avail["wind_speed_ms"] is False
    assert "Renewables" in body["disclaimer"]

    sol_params = client.get("/api/simulations/parameters/SOL-A-01").json()["parameters"]
    sol_avail = {p["parameter"]: p["available"] for p in sol_params}
    assert sol_avail["solar_irradiance_wm2"] is True
    assert sol_avail["inverter_online"] is False

    wt_params = client.get("/api/simulations/parameters/WT-A-01").json()["parameters"]
    wt_avail = {p["parameter"]: p["available"] for p in wt_params}
    assert wt_avail["wind_speed_ms"] is True
    assert wt_avail["solar_irradiance_wm2"] is False

    before = next(
        a
        for a in client.get("/api/assets", params={"utility": "renewables"}).json()
        if a["id"] == "INV-C-01"
    )
    before_health = before["health"]
    before_status = before["status"]

    run = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "INV-C-01",
            "parameter": "inverter_online",
            "absolute_value": 0.0,
        },
    )
    assert run.status_code == 200, run.text
    result = run.json()
    assert result["physics_based"] is False
    assert result["available"] is True
    assert result["projected_condition"] == "unavailable"
    assert result["projected_value"] == 0.0
    assert "INVERTER_OFFLINE" in "".join(result.get("rule_refs") or [])
    assert "POC ASSUMPTION" in result["explanation"]
    assert "Renewables" in result["disclaimer"] or "plant" in result["disclaimer"].lower()

    shortfall = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "SOL-A-01",
            "parameter": "active_power_kw",
            "absolute_value": round(
                250.0 * (1.0 - renewables_health.POWER_SHORTFALL_CRITICAL), 2
            ),
        },
    )
    assert shortfall.status_code == 200, shortfall.text
    assert shortfall.json()["projected_condition"] == "critical"

    energy = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "SOL-A-01",
            "parameter": "energy_today_kwh",
            "absolute_value": 5.0,
        },
    )
    assert energy.status_code == 200, energy.text
    assert energy.json()["available"] is True
    assert energy.json()["projected_condition"] == "healthy"

    after = next(
        a
        for a in client.get("/api/assets", params={"utility": "renewables"}).json()
        if a["id"] == "INV-C-01"
    )
    assert after["health"] == before_health
    assert after["status"] == before_status

    bl = client.get("/api/simulations/baseline/INV-C-01").json()
    online = next(m for m in bl["metrics"] if m["metric_key"] == "inverter_online")
    assert abs(float(online["value"]) - 1.0) < 0.01
