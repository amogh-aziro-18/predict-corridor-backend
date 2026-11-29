"""Phase H — thin operational compliance posture (not certified)."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import db_dep
from app.api.schemas.compliance import CompliancePostureOut
from app.services.compliance_posture_service import CompliancePostureService

router = APIRouter()


@router.get("/compliance", response_model=CompliancePostureOut)
def get_compliance_posture(db: Session = Depends(db_dep)) -> CompliancePostureOut:
    """
    Live-derived operational posture lenses for operators.

    Not ISO/CPCB certificates, not audit scores, not a regulator evidence pack.
    """
    return CompliancePostureService(db).build_posture()
