"""GET /ai/recommendations — operational intelligence recommendations."""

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


@router.get("/ai/recommendations", response_model=list[RecommendationOut])
def list_ai_recommendations(
    db: Session = Depends(db_dep),
    mode: RecommendationMode = Query(
        default="fast",
        description="Same mode semantics as GET /recommendations (default fast).",
    ),
) -> list[RecommendationOut]:
    """Legacy AI route — same recommendations as /recommendations (default fast)."""
    return RecommendationService(db).list_recommendations(
        **flags_for_recommendation_mode(mode)
    )
