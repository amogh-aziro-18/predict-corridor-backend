"""Phase H — thin operational compliance posture."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.services.corridor_report_service import LIVE_REPORT_UTILITIES


def test_compliance_posture_live_not_certified() -> None:
    client = TestClient(app)
    res = client.get("/api/compliance")
    assert res.status_code == 200, res.text
    body = res.json()

    assert body["assessment_kind"] == "operational_posture_not_certified"
    assert body["certified"] is False
    assert body["generated_at"]
    assert "not a certified" in body["disclaimer"].lower() or "not iso" in body[
        "disclaimer"
    ].lower()
    assert "cpcb" in body["disclaimer"].lower()  # honesty mention only
    assert body["corridor_status"] in {"stable", "watch", "attention_needed"}
    assert body["overall_posture"]

    # Scaffold MessageResponse gone.
    assert body.get("message") != "Compliance endpoint scaffold - not implemented in Sprint 1"

    totals = body["totals"]
    assert totals["live_utility_count"] == 9
    assert totals["port_included"] is False
    assert totals["live_utility_count"] == len(LIVE_REPORT_UTILITIES)

    lenses = body["lenses"]
    ids = {lens["id"] for lens in lenses}
    assert ids == {
        "ops-corridor",
        "ops-utilities",
        "ops-alerts",
        "context-weather-env",
        "ops-resilience",
    }
    for lens in lenses:
        assert lens["status"] in {"stable", "watch", "attention_needed"}
        assert lens["summary"]
        assert "score" not in lens
        # No fabricated ISO standard titles.
        assert "ISO 14001" not in lens["title"]
        assert "ISO 45001" not in lens["title"]
        assert "CPCB" not in lens["title"]

    assert "scaffold" not in str(body).lower()
    # Must not sell certified ISO register / next-audit calendars as product rows.
    assert all("ISO " not in lens["title"] for lens in lenses)
    assert "next audit" not in str(body).lower()
    assert "last audit" not in str(body).lower()
    # Scores as compliance % must not appear on lenses.
    assert all("%" not in lens["summary"] or "0–100" in lens["summary"] or "0-100" in lens["summary"] for lens in lenses)


def test_compliance_utilities_lens_excludes_port() -> None:
    client = TestClient(app)
    body = client.get("/api/compliance").json()
    util_lens = next(l for l in body["lenses"] if l["id"] == "ops-utilities")
    assert util_lens["evidence_refs"].get("port_included") is False
