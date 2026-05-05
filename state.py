"""
Shared state schema for the multi-agent document review pipeline.
Every agent reads from and writes to this TypedDict via LangGraph's state graph.
"""

from typing import Annotated, TypedDict, Optional
from langgraph.graph.message import add_messages


class ReviewSection(TypedDict):
    score: int          # 0–100
    issues: list[str]
    suggestions: list[str]
    summary: str


class DocumentReviewState(TypedDict):
    # ── Input ──────────────────────────────────────────────
    document_text: str
    document_title: str

    # ── Agent outputs (populated progressively) ────────────
    grammar_review:     Optional[ReviewSection]
    clarity_review:     Optional[ReviewSection]
    structure_review:   Optional[ReviewSection]
    tone_review:        Optional[ReviewSection]
    factual_review:     Optional[ReviewSection]

    # ── Orchestrator / meta ────────────────────────────────
    overall_score:      Optional[int]
    executive_summary:  Optional[str]
    final_report:       Optional[str]

    # ── Control flow ───────────────────────────────────────
    current_agent:      Optional[str]
    errors:             list[str]
    messages:           Annotated[list, add_messages]
