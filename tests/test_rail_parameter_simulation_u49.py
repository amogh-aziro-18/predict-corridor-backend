"""U4.9 — Rail parameter what-if (Digital Twin threshold projection)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.schemas.telemetry import TelemetryEnvelope
from app.db.seed import seed_all
from app.db.session import SessionLocal
from app.main import app
from app.services.parameter_simulation import (
    RAIL_PARAMETERS,
    list_supported_parameters,
    nominal_from_profile,
    project_parameter,
)
from app.services.telemetry_service import TelemetryService
from app.utilities.rail import health as rail_health
from app.utilities.rail.metrics import ASSET_TYPE_METRICS
from app.utilities.rail.seed_catalog import RAIL_ASSET_IDS


def _ensure_rail_metric(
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
        utility_kind="rail",
        evaluate_power=False,
        evaluate_gas=False,
        evaluate_communications=False,
        evaluate_road=False,
        evaluate_buildings=False,
        evaluate_renewables=False,
        evaluate_airport=False,
        evaluate_rail=False,
    )


def test_rail_parameter_catalog() -> None:
    keys = {
        p["parameter"]
        for p in list_supported_parameters("rail", set(RAIL_PARAMETERS))
    }
    assert keys == set(RAIL_PARAMETERS)
    assert keys == {
        "power_draw_kw",
        "signal_ok",
        "interlocking_ok",
        "traction_load_pct",
        "voltage_kv",
        "substation_online",
        "siding_occupancy_pct",
    }
    assert list_supported_parameters("rail", set())[0]["available"] is False


def test_rail_per_type_catalog_availability() -> None:
    sig = list_supported_parameters(
        "rail", set(ASSET_TYPE_METRICS["signalling_cabin"])
    )
    sig_avail = {p["parameter"] for p in sig if p["available"]}
    assert sig_avail == {"power_draw_kw", "signal_ok", "interlocking_ok"}
    assert "traction_load_pct" not in sig_avail
    assert "siding_occupancy_pct" not in sig_avail

    trac = list_supported_parameters(
        "rail", set(ASSET_TYPE_METRICS["traction_substation"])
    )
    trac_avail = {p["parameter"] for p in trac if p["available"]}
    assert trac_avail == {
        "power_draw_kw",
        "traction_load_pct",
        "voltage_kv",
        "substation_online",
    }

    sid = list_supported_parameters(
        "rail", set(ASSET_TYPE_METRICS["freight_siding"])
    )
    sid_avail = {p["parameter"] for p in sid if p["available"]}
    assert sid_avail == {"power_draw_kw", "siding_occupancy_pct"}


def test_rail_discretes_offline_unavailable() -> None:
    for param, asset_type in (
        ("signal_ok", "signalling_cabin"),
        ("interlocking_ok", "signalling_cabin"),
        ("substation_online", "traction_substation"),
    ):
        ok = project_parameter(
            utility_kind="rail",
            asset_type=asset_type,
            parameter=param,
            baseline_value=1.0,
            delta_percent=None,
            absolute_value=1.0,
        )
        assert ok.condition == "healthy", param

        down = project_parameter(
            utility_kind="rail",
            asset_type=asset_type,
            parameter=param,
            baseline_value=1.0,
            delta_percent=None,
            absolute_value=0.0,
        )
        assert down.condition == "unavailable", param
        assert down.potential_alert is True
        assert f"DISCRETE_OFFLINE={rail_health.DISCRETE_OFFLINE}" in down.rule_refs

        mid = project_parameter(
            utility_kind="rail",
            asset_type=asset_type,
            parameter=param,
            baseline_value=1.0,
            delta_percent=None,
            absolute_value=0.4,
        )
        assert mid.projected_value == 0.0
        assert mid.condition == "unavailable"


def _above_overshoot(nominal: float, fraction: float) -> float:
    """Nudge above band edge to avoid float equality misses on >= thresholds."""
    return round(nominal * (1.0 + fraction) + 0.05, 2)


def _above_rel_dev(nominal: float, fraction: float, *, collapse: bool = False) -> float:
    """Nudge above relative-deviation band edge (swell or collapse)."""
    if collapse:
        return round(nominal * (1.0 - fraction) - 0.05, 2)
    return round(nominal * (1.0 + fraction) + 0.05, 2)


def test_rail_traction_and_occupancy_overshoot_bands() -> None:
    traction_nominal = 55.0
    warn = project_parameter(
        utility_kind="rail",
        asset_type="traction_substation",
        parameter="traction_load_pct",
        baseline_value=55.0,
        delta_percent=None,
        absolute_value=_above_overshoot(
            traction_nominal, rail_health.TRACTION_OVER_WARN
        ),
        nominal_value=traction_nominal,
    )
    assert warn.condition == "warning"
    assert "TRACTION_OVER_WARN" in "".join(warn.rule_refs)
    assert "overshoot" in warn.explanation.lower()

    high = project_parameter(
        utility_kind="rail",
        asset_type="traction_substation",
        parameter="traction_load_pct",
        baseline_value=55.0,
        delta_percent=None,
        absolute_value=_above_overshoot(
            traction_nominal, rail_health.TRACTION_OVER_HIGH
        ),
        nominal_value=traction_nominal,
    )
    assert high.condition == "high_risk"

    crit = project_parameter(
        utility_kind="rail",
        asset_type="traction_substation",
        parameter="traction_load_pct",
        baseline_value=55.0,
        delta_percent=None,
        absolute_value=_above_overshoot(
            traction_nominal, rail_health.TRACTION_OVER_CRITICAL
        ),
        nominal_value=traction_nominal,
    )
    assert crit.condition == "critical"
    assert "TRACTION_OVER_CRITICAL" in "".join(crit.rule_refs)

    occ_nominal = 40.0
    occ_crit = project_parameter(
        utility_kind="rail",
        asset_type="freight_siding",
        parameter="siding_occupancy_pct",
        baseline_value=40.0,
        delta_percent=None,
        absolute_value=_above_overshoot(occ_nominal, rail_health.OCC_OVER_CRITICAL),
        nominal_value=occ_nominal,
    )
    assert occ_crit.condition == "critical"
    assert "OCC_OVER_CRITICAL" in "".join(occ_crit.rule_refs)
    assert "overshoot" in occ_crit.explanation.lower()


def test_rail_power_and_voltage_relative_deviation_bands() -> None:
    power_nominal = 12.0
    warn = project_parameter(
        utility_kind="rail",
        asset_type="signalling_cabin",
        parameter="power_draw_kw",
        baseline_value=12.0,
        delta_percent=None,
        absolute_value=_above_rel_dev(power_nominal, rail_health.POWER_REL_WARN),
        nominal_value=power_nominal,
    )
    assert warn.condition == "warning"
    assert "POWER_REL_WARN" in "".join(warn.rule_refs)
    assert "relative deviation" in warn.explanation.lower()

    high = project_parameter(
        utility_kind="rail",
        asset_type="signalling_cabin",
        parameter="power_draw_kw",
        baseline_value=12.0,
        delta_percent=None,
        absolute_value=_above_rel_dev(power_nominal, rail_health.POWER_REL_HIGH),
        nominal_value=power_nominal,
    )
    assert high.condition == "high_risk"

    crit = project_parameter(
        utility_kind="rail",
        asset_type="signalling_cabin",
        parameter="power_draw_kw",
        baseline_value=12.0,
        delta_percent=None,
        absolute_value=_above_rel_dev(power_nominal, rail_health.POWER_REL_CRITICAL),
        nominal_value=power_nominal,
    )
    assert crit.condition == "critical"
    assert "POWER_REL_CRITICAL" in "".join(crit.rule_refs)

    voltage_nominal = 25.0
    v_warn = project_parameter(
        utility_kind="rail",
        asset_type="traction_substation",
        parameter="voltage_kv",
        baseline_value=25.0,
        delta_percent=None,
        absolute_value=_above_rel_dev(
            voltage_nominal, rail_health.VOLTAGE_REL_WARN, collapse=True
        ),
        nominal_value=voltage_nominal,
    )
    assert v_warn.condition == "warning"
    assert "VOLTAGE_REL_WARN" in "".join(v_warn.rule_refs)

    v_high = project_parameter(
        utility_kind="rail",
        asset_type="traction_substation",
        parameter="voltage_kv",
        baseline_value=25.0,
        delta_percent=None,
        absolute_value=_above_rel_dev(voltage_nominal, rail_health.VOLTAGE_REL_HIGH),
        nominal_value=voltage_nominal,
    )
    assert v_high.condition == "high_risk"

    v_crit = project_parameter(
        utility_kind="rail",
        asset_type="traction_substation",
        parameter="voltage_kv",
        baseline_value=25.0,
        delta_percent=None,
        absolute_value=_above_rel_dev(
            voltage_nominal, rail_health.VOLTAGE_REL_CRITICAL, collapse=True
        ),
        nominal_value=voltage_nominal,
    )
    assert v_crit.condition == "critical"
    assert "VOLTAGE_REL_CRITICAL" in "".join(v_crit.rule_refs)


def test_rail_no_baseline_unavailable() -> None:
    missing = project_parameter(
        utility_kind="rail",
        asset_type="traction_substation",
        parameter="traction_load_pct",
        baseline_value=None,
        delta_percent=None,
        absolute_value=70.0,
        nominal_value=55.0,
    )
    assert missing.available is False
    assert missing.condition == "UNAVAILABLE"


def test_rail_nominal_from_profile() -> None:
    assert (
        nominal_from_profile("power_draw_kw", {"nominal_power_draw_kw": 180.0})
        == 180.0
    )
    assert (
        nominal_from_profile(
            "traction_load_pct", {"nominal_traction_load_pct": 55.0}
        )
        == 55.0
    )
    assert (
        nominal_from_profile("voltage_kv", {"nominal_voltage_kv": 25.0}) == 25.0
    )
    assert (
        nominal_from_profile(
            "siding_occupancy_pct", {"nominal_siding_occupancy_pct": 40.0}
        )
        == 40.0
    )
    assert nominal_from_profile("traction_load_pct", {}) is None


def test_rail_parameters_endpoint_and_what_if_api() -> None:
    seed_all()
    db = SessionLocal()
    try:
        _ensure_rail_metric(db, "SIG-A-01", "power_draw_kw", 12.0, unit="kW")
        _ensure_rail_metric(db, "SIG-A-01", "signal_ok", 1.0, unit="0/1")
        _ensure_rail_metric(db, "SIG-A-01", "interlocking_ok", 1.0, unit="0/1")
        _ensure_rail_metric(db, "TRAC-C-01", "power_draw_kw", 195.0, unit="kW")
        _ensure_rail_metric(db, "TRAC-C-01", "traction_load_pct", 62.0, unit="%")
        _ensure_rail_metric(db, "TRAC-C-01", "voltage_kv", 24.5, unit="kV")
        _ensure_rail_metric(db, "TRAC-C-01", "substation_online", 1.0, unit="0/1")
        _ensure_rail_metric(db, "SID-A-01", "power_draw_kw", 6.0, unit="kW")
        _ensure_rail_metric(db, "SID-A-01", "siding_occupancy_pct", 40.0, unit="%")
    finally:
        db.close()

    client = TestClient(app)
    assets = client.get("/api/assets", params={"utility": "rail"}).json()
    assert len(assets) == len(RAIL_ASSET_IDS)

    sig_params = client.get("/api/simulations/parameters/SIG-A-01")
    assert sig_params.status_code == 200, sig_params.text
    body = sig_params.json()
    names = {p["parameter"] for p in body["parameters"]}
    assert names == set(RAIL_PARAMETERS)
    avail = {p["parameter"]: p["available"] for p in body["parameters"]}
    assert avail["power_draw_kw"] is True
    assert avail["signal_ok"] is True
    assert avail["interlocking_ok"] is True
    assert avail["traction_load_pct"] is False
    assert avail["siding_occupancy_pct"] is False
    assert "Rail" in body["disclaimer"]
    assert "CENELEC" in body["disclaimer"] or "traction-power-flow" in body["disclaimer"]

    before = next(
        a
        for a in client.get("/api/assets", params={"utility": "rail"}).json()
        if a["id"] == "SIG-A-01"
    )
    before_health = before["health"]
    before_status = before["status"]

    run = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "SIG-A-01",
            "parameter": "signal_ok",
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
    assert "Rail" in result["disclaimer"] or "CENELEC" in result["disclaimer"]

    traction_crit = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "TRAC-C-01",
            "parameter": "traction_load_pct",
            "absolute_value": _above_overshoot(
                62.0, rail_health.TRACTION_OVER_CRITICAL
            ),
        },
    )
    assert traction_crit.status_code == 200, traction_crit.text
    assert traction_crit.json()["projected_condition"] == "critical"
    assert "TRACTION_OVER" in "".join(traction_crit.json().get("rule_refs") or [])

    voltage_high = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "TRAC-C-01",
            "parameter": "voltage_kv",
            "absolute_value": _above_rel_dev(24.5, rail_health.VOLTAGE_REL_HIGH),
        },
    )
    assert voltage_high.status_code == 200, voltage_high.text
    assert voltage_high.json()["projected_condition"] == "high_risk"
    assert "VOLTAGE_REL" in "".join(voltage_high.json().get("rule_refs") or [])

    occ_crit = client.post(
        "/api/simulations/parameter-what-if",
        json={
            "asset_id": "SID-A-01",
            "parameter": "siding_occupancy_pct",
            "absolute_value": _above_overshoot(
                40.0, rail_health.OCC_OVER_CRITICAL
            ),
        },
    )
    assert occ_crit.status_code == 200, occ_crit.text
    assert occ_crit.json()["projected_condition"] == "critical"
    assert "OCC_OVER" in "".join(occ_crit.json().get("rule_refs") or [])

    after = next(
        a
        for a in client.get("/api/assets", params={"utility": "rail"}).json()
        if a["id"] == "SIG-A-01"
    )
    assert after["health"] == before_health
    assert after["status"] == before_status

    bl = client.get("/api/simulations/baseline/SIG-A-01").json()
    signal = next(m for m in bl["metrics"] if m["metric_key"] == "signal_ok")
    assert abs(float(signal["value"]) - 1.0) < 0.01
