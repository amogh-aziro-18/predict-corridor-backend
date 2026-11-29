"""Phase F / F+ — moment-in-time corridor report library (JSON + PDF)."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.api.deps import db_dep
from app.api.schemas.reports import (
    AvailableReportOut,
    CorridorReportSnapshotOut,
    ReportSnapshotOut,
)
from app.services.corridor_report_service import CorridorReportService

router = APIRouter()


@router.get("/reports", response_model=list[AvailableReportOut])
def list_reports() -> list[AvailableReportOut]:
    """Four live report templates — not scheduled BI / not mock theater."""
    return CorridorReportService.list_available_reports()


# Phase F back-compat aliases → corridor-ops (register before {report_id} catch-alls).


@router.get("/reports/corridor-snapshot", response_model=CorridorReportSnapshotOut)
def corridor_snapshot_alias(db: Session = Depends(db_dep)) -> CorridorReportSnapshotOut:
    """Alias of corridor-ops in the Phase F JSON shape (keep for FE/back-compat)."""
    return CorridorReportService(db).build_corridor_snapshot()


@router.get("/reports/corridor-snapshot.pdf")
def corridor_snapshot_pdf_alias(db: Session = Depends(db_dep)) -> Response:
    """Alias PDF for corridor-ops (Phase F path)."""
    svc = CorridorReportService(db)
    snap = svc.build_ops_snapshot()
    pdf_bytes = svc.render_corridor_snapshot_pdf(snap)
    stamp = snap.generated_at.strftime("%Y%m%dT%H%M%SZ")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": (
                f'attachment; filename="corridor-ops-{stamp}.pdf"'
            )
        },
    )


@router.get("/reports/{report_id}/snapshot", response_model=ReportSnapshotOut)
def report_snapshot(report_id: str, db: Session = Depends(db_dep)) -> ReportSnapshotOut:
    """Moment-in-time JSON snapshot for a catalog report id."""
    return CorridorReportService(db).build_snapshot(report_id)


@router.get("/reports/{report_id}/snapshot.pdf")
def report_snapshot_pdf(report_id: str, db: Session = Depends(db_dep)) -> Response:
    """PDF of the same moment-in-time snapshot fields."""
    snap, pdf_bytes = CorridorReportService(db).render_snapshot_pdf(report_id)
    stamp = snap.generated_at.strftime("%Y%m%dT%H%M%SZ")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{snap.report_id}-{stamp}.pdf"'
            )
        },
    )
