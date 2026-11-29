"""Phase F / F+ — moment-in-time corridor report library."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.schemas.recommendation import RecommendationOut
from app.api.schemas.reports import (
    CorridorReportMetaOut,
    CorridorReportSnapshotOut,
    CorridorReportTotalsOut,
    CorridorReportUtilityOut,
    ReportSnapshotOut,
)
from app.main import app
from app.services.corridor_report_service import (
    LIVE_REPORT_UTILITIES,
    REPORT_CATALOG,
    SNAPSHOT_DISCLAIMER,
    THEATER_REPORT_IDS,
    CorridorReportService,
    _render_snapshot_pdf,
    render_report_pdf,
)


def _fake_recs() -> list[RecommendationOut]:
    now = datetime.now(timezone.utc)
    return [
        RecommendationOut(
            id="rec-demo-1",
            priority="high",
            severity="high",
            title="Demo power recommendation",
            description="Fixture for report snapshot.",
            affected_asset="FDR-A-01",
            affected_zone="zone-a",
            recommendation="Inspect feeder.",
            estimated_business_impact="demo",
            confidence=0.8,
            generated_at=now,
            scenario_key="normal",
            rule_code="power_demo",
            source="telemetry",
        ),
        RecommendationOut(
            id="rec-demo-2",
            priority="medium",
            severity="medium",
            title="Demo weather note",
            description="Fixture weather OI.",
            affected_asset="RD-A-01",
            affected_zone="zone-a",
            recommendation="Monitor road.",
            estimated_business_impact="demo",
            confidence=0.6,
            generated_at=now,
            rule_code="weather_demo",
            source="weather",
        ),
    ]


def test_catalog_has_four_live_templates_no_theater() -> None:
    client = TestClient(app)
    res = client.get("/api/reports")
    assert res.status_code == 200, res.text
    body = res.json()
    ids = {r["id"] for r in body}
    assert ids == {"corridor-ops", "utility-performance", "oi-digest", "pdm-outlook"}
    assert not (ids & THEATER_REPORT_IDS)
    assert "rep-3" not in ids and "rep-6" not in ids
    for row in body:
        assert "JSON" in row["formats"] and "PDF" in row["formats"]
        assert "live at generation" in row["cadence_note"].lower()
        assert row["excel_csv_status"] == "not_live"


def test_live_report_utilities_are_nine_without_port() -> None:
    assert len(LIVE_REPORT_UTILITIES) == 9
    assert "port" not in LIVE_REPORT_UTILITIES
    assert len(REPORT_CATALOG) == 4


def test_each_snapshot_endpoint_200() -> None:
    client = TestClient(app)
    with patch(
        "app.services.corridor_report_service.RecommendationService.list_recommendations",
        return_value=_fake_recs(),
    ), patch.object(
        CorridorReportService,
        "_pdm_utility_slices",
        return_value=[],
    ), patch.object(
        CorridorReportService,
        "_forecast_status_slices",
        return_value=[],
    ):
        for rid in ("corridor-ops", "utility-performance", "oi-digest", "pdm-outlook"):
            res = client.get(f"/api/reports/{rid}/snapshot")
            assert res.status_code == 200, (rid, res.text)
            body = res.json()
            assert body["report_id"] == rid
            assert body["generated_at"]
            assert "port" not in {
                u["utility"].lower() for u in body.get("utilities") or []
            }
            pdf = client.get(f"/api/reports/{rid}/snapshot.pdf")
            assert pdf.status_code == 200, (rid, pdf.text)
            assert pdf.headers["content-type"].startswith("application/pdf")
            assert pdf.content[:4] == b"%PDF"


def test_corridor_snapshot_alias_still_works() -> None:
    client = TestClient(app)
    with patch(
        "app.services.corridor_report_service.RecommendationService.list_recommendations",
        return_value=_fake_recs(),
    ):
        res = client.get("/api/reports/corridor-snapshot")
    assert res.status_code == 200, res.text
    body = res.json()
    assert len(body["utilities"]) == 9
    assert SNAPSHOT_DISCLAIMER[:40] in body["disclaimer"]
    # R1: ops includes rule/cross-utility OI (ML/weather skipped).
    assert isinstance(body["top_recommendations"], list)


def test_oi_digest_source_counts() -> None:
    client = TestClient(app)
    with patch(
        "app.services.corridor_report_service.RecommendationService.list_recommendations",
        return_value=_fake_recs(),
    ):
        res = client.get("/api/reports/oi-digest/snapshot")
    assert res.status_code == 200
    body = res.json()
    assert body["source_counts"].get("telemetry") == 1
    assert body["source_counts"].get("weather") == 1
    assert len(body["recommendations"]) == 2


def test_pdm_outlook_never_calls_train() -> None:
    client = TestClient(app)

    class _FakePdm:
        def status(self):
            return {
                "model": "demo_xgboost",
                "model_version": "1",
                "artifact_exists": False,
                "inference": "train_required",
            }

        def predict_all(self):
            raise AssertionError("predict_all should not run when train_required")

        def train(self, *args, **kwargs):
            raise AssertionError("GET report must never train")

    with patch.object(
        CorridorReportService,
        "_water_pdm",
        return_value=_FakePdm(),
    ), patch.object(
        CorridorReportService,
        "_power_pdm",
        return_value=_FakePdm(),
    ), patch.object(
        CorridorReportService,
        "_gas_pdm",
        return_value=_FakePdm(),
    ), patch.object(
        CorridorReportService,
        "_buildings_pdm",
        return_value=_FakePdm(),
    ), patch.object(
        CorridorReportService,
        "_renewables_pdm",
        return_value=_FakePdm(),
    ), patch.object(
        CorridorReportService,
        "_airport_pdm",
        return_value=_FakePdm(),
    ), patch.object(
        CorridorReportService,
        "_rail_pdm",
        return_value=_FakePdm(),
    ), patch.object(
        CorridorReportService,
        "_forecast_status_slices",
        return_value=[],
    ):
        res = client.get("/api/reports/pdm-outlook/snapshot")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["extras"]["trains_on_generate"] is False
    assert all(u["inference"] == "train_required" for u in body["pdm_utilities"])
    assert all(u["artifact_exists"] is False for u in body["pdm_utilities"])


def test_render_pdf_from_minimal_snapshot() -> None:
    now = datetime.now(timezone.utc)
    snap = CorridorReportSnapshotOut(
        generated_at=now,
        disclaimer=SNAPSHOT_DISCLAIMER,
        overall_posture="STABLE",
        explanation="Fixture explanation.",
        utilities=[
            CorridorReportUtilityOut(
                utility=kind,
                posture="HEALTHY",
                critical_assets=0,
                active_alerts=0,
                asset_count=1,
            )
            for kind in LIVE_REPORT_UTILITIES
        ],
        totals=CorridorReportTotalsOut(total_assets=9, critical_assets=0, active_alerts=0),
        top_recommendations=[],
        meta=CorridorReportMetaOut(),
    )
    pdf = _render_snapshot_pdf(snap)
    assert pdf[:4] == b"%PDF"
    text = pdf.decode("latin-1", errors="ignore")
    assert now.strftime("%Y") in text
    assert "water" in text.lower()
    assert "rail" in text.lower()


def test_unified_ops_pdf() -> None:
    snap = ReportSnapshotOut(
        report_id="corridor-ops",
        title="Corridor Operations Summary",
        generated_at=datetime.now(timezone.utc),
        assessment_kind="moment_in_time_corridor_ops",
        disclaimer=SNAPSHOT_DISCLAIMER,
        cadence_label="Weekly",
        overall_posture="HEALTHY",
        executive_summary=(
            "At generation time the corridor operational posture is HEALTHY "
            "from live Postgres dashboards."
        ),
        utilities=[
            CorridorReportUtilityOut(utility="water", posture="HEALTHY"),
            CorridorReportUtilityOut(utility="rail", posture="STABLE"),
        ],
        totals=CorridorReportTotalsOut(total_assets=2),
    )
    pdf = render_report_pdf(snap)
    assert pdf[:4] == b"%PDF"
    assert b"Corridor Operations" in pdf
    assert b"Executive summary" in pdf
    assert b"not a certified audit" in pdf.lower() or b"certified audit" in pdf.lower()
