"""S0 — fast paths under master-sim load (no hang on Open-Meteo / PdM)."""

from __future__ import annotations

import time
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.services.recommendation_service import RecommendationService


def test_recommendations_default_mode_is_fast() -> None:
    """A2: GET /recommendations defaults to fast (rule + cross_utility; no ML/weather/resilience)."""
    client = TestClient(app)
    calls: list[dict] = []
    real = RecommendationService.list_recommendations

    def _spy(self, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(kwargs)
        return real(self, **kwargs)

    t0 = time.perf_counter()
    with patch.object(RecommendationService, "list_recommendations", _spy):
        res = client.get("/api/recommendations")
    elapsed = time.perf_counter() - t0
    assert res.status_code == 200, res.text
    assert isinstance(res.json(), list)
    assert calls, "default poll must hit RecommendationService"
    assert calls[0].get("include_ml") is False
    assert calls[0].get("include_weather_env") is False
    assert calls[0].get("include_resilience") is False
    assert calls[0].get("include_cross_utility") is True
    assert elapsed < 30.0


def test_corridor_ops_snapshot_is_fast_with_capped_rule_oi() -> None:
    """R1b: ops keeps capped rule+cross OI; ML/weather/resilience stay off the path."""
    client = TestClient(app)
    calls: list[dict] = []
    real = RecommendationService.list_recommendations

    def _spy(self, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(kwargs)
        return real(self, **kwargs)

    t0 = time.perf_counter()
    with patch.object(RecommendationService, "list_recommendations", _spy):
        res = client.get("/api/reports/corridor-ops/snapshot")
    elapsed = time.perf_counter() - t0
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["report_id"] == "corridor-ops"
    assert body["extras"]["recommendations_source"] == "rule_and_cross_utility_oi"
    assert body["extras"]["ml_predict_skipped"] is True
    assert body["extras"]["weather_env_skipped"] is True
    assert calls, "ops snapshot must request capped rule OI"
    assert calls[0].get("include_ml") is False
    assert calls[0].get("include_weather_env") is False
    assert calls[0].get("include_resilience") is False
    # Wall-clock target ≤15s local; allow headroom for cold TestClient/DB.
    assert elapsed < 30.0


def test_corridor_ops_pdf_returns_pdf() -> None:
    client = TestClient(app)
    res = client.get("/api/reports/corridor-ops/snapshot.pdf")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("application/pdf")
    assert res.content[:4] == b"%PDF"


def test_pdm_outlook_skips_predict_all() -> None:
    client = TestClient(app)

    class _FakePdm:
        def status(self):
            return {
                "model": "demo_xgboost",
                "model_version": "1",
                "artifact_exists": True,
                "inference": "available",
            }

        def predict_all(self):
            raise AssertionError("PdM report must not call predict_all")

        def train(self, *args, **kwargs):
            raise AssertionError("GET must never train")

    from app.services.corridor_report_service import CorridorReportService

    with patch.object(CorridorReportService, "_water_pdm", return_value=_FakePdm()), patch.object(
        CorridorReportService, "_power_pdm", return_value=_FakePdm()
    ), patch.object(CorridorReportService, "_gas_pdm", return_value=_FakePdm()), patch.object(
        CorridorReportService, "_buildings_pdm", return_value=_FakePdm()
    ), patch.object(
        CorridorReportService, "_renewables_pdm", return_value=_FakePdm()
    ), patch.object(CorridorReportService, "_airport_pdm", return_value=_FakePdm()), patch.object(
        CorridorReportService, "_rail_pdm", return_value=_FakePdm()
    ), patch.object(CorridorReportService, "_forecast_status_slices", return_value=[]):
        res = client.get("/api/reports/pdm-outlook/snapshot")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["extras"]["predict_skipped"] is True
    assert all(
        u.get("reason", "").startswith("predict_skipped") or u["inference"] == "train_required"
        for u in body["pdm_utilities"]
        if u.get("artifact_exists")
    )


def test_resilience_context_can_skip_zones() -> None:
    from app.db.session import SessionLocal
    from app.services.resilience_assessment_service import ResilienceAssessmentService

    db = SessionLocal()
    try:
        svc = ResilienceAssessmentService(db)
        with patch.object(svc, "assess", wraps=svc.assess) as assess:
            ctx = svc.get_context(hours=6, include_zones=False)
            assert ctx.zones == []
            # Only corridor assess (zone_id=None) — not per-zone.
            assert all(call.kwargs.get("zone_id") is None for call in assess.call_args_list)
    finally:
        db.close()
