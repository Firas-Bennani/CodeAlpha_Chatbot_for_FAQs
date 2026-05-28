"""Pydantic models for the public API."""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Incoming chat message from the frontend."""

    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="anonymous", max_length=128)


class Suggestion(BaseModel):
    """A single FAQ suggestion shown as a clickable chip."""

    id: str
    question: str
    category: str


class ChatResponse(BaseModel):
    """Bot reply returned to the frontend."""

    answer: str
    confidence: Literal["high", "medium", "low"]
    matched_question: Optional[str] = None
    category: Optional[str] = None
    suggestions: List[Suggestion] = Field(default_factory=list)
    typing_delay_ms: int = 600


class HealthResponse(BaseModel):
    """Service heartbeat payload."""

    status: Literal["ok", "warming"]
    dataset_size: int
    model_loaded: bool
    embedding_model: str


class SuggestionsResponse(BaseModel):
    """Starter questions shown on the welcome screen."""

    items: List[Suggestion]
