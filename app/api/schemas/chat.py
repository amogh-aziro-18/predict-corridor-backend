"""Chat co-pilot request/response schemas (Phase I.0 — backend only)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatHistoryMessage(BaseModel):
    role: Literal["user", "assistant", "system"] = "user"
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatHistoryMessage] = Field(default_factory=list, max_length=12)
    current_path: str | None = Field(
        default=None,
        max_length=200,
        description="Optional FE route the operator is viewing (e.g. /ai).",
    )


class ChatResponse(BaseModel):
    reply: str
    grounded: bool = True
    llm_used: bool = False
    refused: bool = False
    sources_used: list[str] = Field(default_factory=list)
    suggested_path: str | None = Field(
        default=None,
        description="Allowlisted in-app path for FE Open link (e.g. /reports). Null when none.",
    )
