"""Operational recommendations API."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import db_dep
from app.api.schemas.recommendation import RecommendationOut
from app.services.recommendation_service import (
    RecommendationMode,
    RecommendationService,
    flags_for_recommendation_mode,
)

router = APIRouter()


@router.get("/recommendations", response_model=list[RecommendationOut])
def list_recommendations(
    db: Session = Depends(db_dep),
    mode: RecommendationMode = Query(
        default="fast",
        description=(
            "fast (default): rule OI + cross_utility for UI polls; "
            "full: also ML PdM drafts, weather/env, and resilience."
        ),
    ),
) -> list[RecommendationOut]:
    return RecommendationService(db).list_recommendations(
        **flags_for_recommendation_mode(mode)
    )


@router.get("/recommendations/high-priority", response_model=list[RecommendationOut])
def list_high_priority_recommendations(
    db: Session = Depends(db_dep),
    mode: RecommendationMode = Query(
        default="fast",
        description="Same mode semantics as GET /recommendations (default fast).",
    ),
) -> list[RecommendationOut]:
    return RecommendationService(db).list_high_priority(
        **flags_for_recommendation_mode(mode)
    )