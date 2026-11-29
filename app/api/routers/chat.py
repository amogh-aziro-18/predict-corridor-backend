"""POST /chat — grounded platform co-pilot (Phase I.0 backend only)."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import db_dep
from app.api.schemas.chat import ChatRequest, ChatResponse
from app.services.chat_service import ChatService

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, db: Session = Depends(db_dep)) -> ChatResponse:
    """
    Grounded co-pilot turn.

    Uses a small fast context pack (live utilities, light posture, mode=fast
    recommendations). Optional OpenAI phrasing; deterministic fallback otherwise.
    Read-only — no ML train, no work-order create.
    """
    history = [{"role": h.role, "content": h.content} for h in body.history]
    result = ChatService(db).chat(
        message=body.message,
        history=history,
        current_path=body.current_path,
    )
    return ChatResponse(**result)
