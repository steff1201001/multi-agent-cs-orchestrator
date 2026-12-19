"""LangGraph state for a single inquiry thread."""

from __future__ import annotations

from typing import Any, TypedDict


class GraphState(TypedDict, total=False):
    session_id: str
    thread_id: str
    customer_id: str
    inquiry: str
    conversation: list[dict[str, Any]]
    customer_summary: dict[str, Any]
    intent: dict[str, Any]
    knowledge: dict[str, Any]
    tool_calls: list[dict[str, Any]]
    resolution: dict[str, Any]
    compliance: dict[str, Any]
    hitl_required: bool
    human_review: dict[str, Any] | None
    escalation: dict[str, Any] | None
    needs_escalation: bool
    final_response: dict[str, Any]
    errors: list[str]
