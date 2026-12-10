"""Pydantic models = the API contract in frontend/README.md. FastAPI validates every response
against them, so the backend cannot silently drift from what the frontend expects."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


# ---------- requests
class AnalyzeRequest(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    description: str = Field(min_length=1, max_length=10000)
    application: Optional[str] = ""
    environment: Optional[str] = ""
    user_role: Optional[str] = None   # ignored: the role comes from the users table
    analyst_id: Optional[str] = None  # ignored: the analyst comes from the X-Analyst-Id header


class FeedbackRequest(BaseModel):
    analysis_id: str
    item_type: Literal["match", "fix"]
    item_id: str
    verdict: Literal["useful", "incorrect", "unresolved"]
    comment: Optional[str] = ""
    reviewer: Optional[str] = None


class DecisionRequest(BaseModel):
    analysis_id: str
    decision: Literal["accepted", "edited", "rejected", "escalated"]
    reviewer: Optional[str] = None
    recommendation_shown_at: Optional[str] = None
    edited_text: Optional[str] = None
    escalate_to: Optional[str] = None
    reason: Optional[str] = None


class ResolveRequest(BaseModel):
    analysis_id: str
    resolution_note: Optional[str] = ""
    reviewer: Optional[str] = None
    recommendation_shown_at: Optional[str] = None


# ---------- /analyze response
class Label(BaseModel):
    label: str
    confidence: float


class CategoryLabel(Label):
    top_words: list[str] = []


class PriorityLabel(Label):
    rule_fired: Optional[str] = None


class Classification(BaseModel):
    category: CategoryLabel
    subcategory: Label
    priority: PriorityLabel
    type: Label


class SimilarTicket(BaseModel):
    ticket_id: str
    subject: str
    category: Optional[str]
    priority: Optional[str]
    application: Optional[str]
    status: Optional[str]
    created_at: Optional[str]
    resolution: str
    score: float
    is_duplicate: bool


class Step(BaseModel):
    text: str
    citations: list[str]
    verified: bool


class Path(BaseModel):
    path_id: str
    title: str
    steps: list[Step]


class Evidence(BaseModel):
    source_id: str
    source_type: Literal["ticket", "kb"]
    excerpt: str
    why: str


class Recommendation(BaseModel):
    paths: list[Path]
    evidence: list[Evidence]


class Confidence(BaseModel):
    score: float
    band: Literal["high", "medium", "low"]
    signals: dict[str, float]
    reason: str


class Escalation(BaseModel):
    suggested_group: str
    clarifying_question: Optional[str]


class Timestamps(BaseModel):
    created_at: str
    recommendation_at: str


class AnalyzeResponse(BaseModel):
    ticket_id: str
    analysis_id: str
    timestamps: Timestamps
    classification: Classification
    similar_tickets: list[SimilarTicket]
    recommendation: Recommendation
    confidence: Confidence
    escalation: Escalation


# ---------- other responses
class StatusResponse(BaseModel):
    status: str = "ok"


class DecisionResponse(StatusResponse):
    decided_at: str


class ResolveResponse(StatusResponse):
    resolved_at: str
    time_to_resolve_minutes: Optional[float]


class SearchTicket(BaseModel):
    ticket_id: str
    subject: str
    body: str
    resolution: str
    category: Optional[str]
    subcategory: Optional[str]
    priority: Optional[str]
    application: Optional[str]
    environment: Optional[str]
    assignment_group: Optional[str]
    status: Optional[str]
    created_at: Optional[str]
    score: Optional[float] = None


class SearchResponse(BaseModel):
    results: list[SearchTicket]
    total: int


class FiltersResponse(BaseModel):
    application: list[str]
    category: list[str]
    status: list[str]
    assignment_group: list[str]
    environment: list[str]
