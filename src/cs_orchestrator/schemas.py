"""Pydantic contracts for agent decisions, tools, and the final response."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


IntentName = Literal[
    "account_status",
    "transaction_lookup",
    "payment_inquiry",
    "fraud_or_dispute",
    "lost_or_stolen_card",
    "policy_question",
    "speak_to_human",
    "unknown",
]

RiskLevel = Literal["low", "medium", "high"]
ResolutionStatus = Literal[
    "resolved",
    "awaiting_human",
    "escalated",
    "needs_information",
    "failed",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class IntentResult(BaseModel):
    intent: IntentName
    confidence: float = Field(ge=0.0, le=1.0)
    entities: dict[str, Any] = Field(default_factory=dict)
    rationale: str
    suggested_route: Literal["knowledge", "tools", "escalate", "clarify"]
    source: Literal["deterministic", "llm"] = "deterministic"
    risk_hint: RiskLevel = "low"


class KnowledgeHit(BaseModel):
    article_id: str
    title: str
    snippet: str
    score: float = Field(ge=0.0)


class KnowledgeResult(BaseModel):
    query: str
    hits: list[KnowledgeHit] = Field(default_factory=list)
    summary: str
    sufficient: bool


class ToolCallRecord(BaseModel):
    tool_name: Literal["account_status", "transaction_lookup", "case_creation"]
    arguments: dict[str, Any]
    ok: bool
    result: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    attempt: int = 1
    recovered: bool = False


class ResolutionPlan(BaseModel):
    action: str
    customer_message: str
    tools_used: list[str] = Field(default_factory=list)
    case_id: str | None = None
    unresolved: bool = False
    failure_reason: str | None = None


class ComplianceDecision(BaseModel):
    allowed: bool
    risk_level: RiskLevel
    hitl_required: bool
    reasons: list[str] = Field(default_factory=list)
    redactions: list[str] = Field(default_factory=list)
    policy_notes: list[str] = Field(default_factory=list)


class HumanReviewDecision(BaseModel):
    approved: bool
    reviewer: str = "human-reviewer"
    note: str | None = None


class EscalationDecision(BaseModel):
    required: bool
    queue: str | None = None
    reason: str | None = None
    case_id: str | None = None
    customer_message: str | None = None


class CustomerSummary(BaseModel):
    customer_id: str
    display_name: str
    relationship_notes: str = ""
    last_intents: list[str] = Field(default_factory=list)
    open_cases: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    last_resolution: str | None = None
    updated_at: datetime = Field(default_factory=utc_now)


class ConversationTurn(BaseModel):
    role: Literal["customer", "agent", "system"]
    content: str
    timestamp: datetime = Field(default_factory=utc_now)


class AuditEvent(BaseModel):
    event_id: str
    timestamp: datetime = Field(default_factory=utc_now)
    session_id: str
    thread_id: str
    customer_id: str
    agent: str
    event_type: Literal["decision", "tool_call", "interrupt", "memory", "recovery", "error"]
    payload: dict[str, Any] = Field(default_factory=dict)


class OrchestratorResponse(BaseModel):
    session_id: str
    thread_id: str
    customer_id: str
    status: ResolutionStatus
    intent: IntentResult
    knowledge: KnowledgeResult | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    compliance: ComplianceDecision | None = None
    escalation: EscalationDecision | None = None
    human_review: HumanReviewDecision | None = None
    customer_message: str
    audit_event_count: int = 0
    memory_summary: CustomerSummary | None = None

    @field_validator("customer_message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("customer_message must not be blank")
        return value


class InquiryRequest(BaseModel):
    customer_id: str
    message: str
    session_id: str | None = None

    @field_validator("customer_id", "message")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be blank")
        return value.strip()
