"""Phase I.0 / I.2 — grounded chat API smoke (navigation + refuse)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_chat_live_utilities_question_is_grounded() -> None:
    client = TestClient(app)
    res = client.post(
        "/api/chat",
        json={"message": "What utilities are live on this platform?"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["grounded"] is True
    assert body["refused"] is False
    assert isinstance(body["reply"], str) and body["reply"]
    assert "recommendations_mode_fast" in body["sources_used"]
    assert "live_utilities" in body["sources_used"]
    # Port must not be claimed as live.
    assert "port" not in body["reply"].lower() or "out of scope" in body["reply"].lower()


def test_chat_off_topic_is_refused() -> None:
    client = TestClient(app)
    res = client.post(
        "/api/chat",
        json={"message": "Write me a pasta recipe and tell a joke"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["refused"] is True
    assert body["grounded"] is True
    assert body["llm_used"] is False
    assert "corridor" in body["reply"].lower()


def test_chat_report_navigation_points_to_reports() -> None:
    client = TestClient(app)
    res = client.post(
        "/api/chat",
        json={"message": "How do I download a report?"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["refused"] is False
    assert body["suggested_path"] == "/reports"
    assert "platform_route_map" in body["sources_used"]
    assert "/reports" in body["reply"]
    assert "Reports" in body["reply"]


def test_chat_gis_navigation_points_to_gis() -> None:
    client = TestClient(app)
    res = client.post(
        "/api/chat",
        json={"message": "Where is GIS?"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["refused"] is False
    assert body["suggested_path"] == "/gis"
    assert "/gis" in body["reply"]
