"""Phase G — read-only platform settings posture."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.services.corridor_report_service import LIVE_REPORT_UTILITIES


def test_settings_endpoint_read_only_truth() -> None:
    client = TestClient(app)
    res = client.get("/api/settings")
    assert res.status_code == 200, res.text
    body = res.json()

    assert body["writable"] is False
    assert body["assessment_kind"] == "read_only_platform_posture"
    assert "not a writable" in body["disclaimer"].lower() or "read-only" in body[
        "disclaimer"
    ].lower()

    # Scaffold MessageResponse is gone.
    assert "message" not in body or body.get("message") is None
    assert "scaffold" not in str(body).lower()

    assert body["live_utility_count"] == 9
    assert body["port_included"] is False
    assert set(body["live_utilities"]) == set(LIVE_REPORT_UTILITIES)
    assert "port" not in {u.lower() for u in body["live_utilities"]}
    assert body["zones"] == ["zone-a", "zone-b", "zone-c", "zone-d"]

    wo = body["work_orders_policy"]
    assert wo["human_initiated_only"] is True
    assert wo["auto_create_from_alerts"] is False
    assert wo["auto_create_from_oi"] is False
    assert wo["auto_create_from_ml"] is False

    pred = body["predictive"]
    assert pred["get_never_trains"] is True
    assert pred["rules_are_health"] is True
    assert pred["ml_is_decision_support"] is True
    assert pred["forecast_horizon_hours"] == 1.0
    # Live POC claim is ~1h — not "14 days" theater as the horizon value.
    assert pred["forecast_horizon_poc"].strip().lower() not in {"14 days", "14 day"}
    assert "1h" in pred["forecast_horizon_poc"].lower() or "1 hour" in pred[
        "forecast_horizon_poc"
    ].lower()
    assert pred["get_never_trains"] is True

    sim = body["simulation"]
    assert "app.simulator.corridor" in sim["master_cli"]
    assert "mixed" in sim["default_mode"]
    assert "240" not in str(sim)

    reports = body["reports"]
    assert reports["snapshot_kind"] == "moment_in_time"
    assert set(reports["template_ids"]) == {
        "corridor-ops",
        "utility-performance",
        "oi-digest",
        "pdm-outlook",
    }

    assert body["identity_persisted"] is False
    domains = {d["name"]: d["status"] for d in body["data_domains"]}
    assert domains.get("Port utility") == "out_of_scope"


def test_settings_not_message_placeholder() -> None:
    client = TestClient(app)
    res = client.get("/api/settings")
    assert res.status_code == 200
    body = res.json()
    assert body.get("app_name")
    assert body.get("app_env")
