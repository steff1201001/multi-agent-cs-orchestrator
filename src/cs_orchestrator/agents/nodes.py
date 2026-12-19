"""LangGraph nodes for routing, retrieval, tools, compliance, HITL, and escalation."""

from __future__ import annotations

from typing import Any, Callable

from langgraph.types import interrupt

from cs_orchestrator.audit import AuditLogger
from cs_orchestrator.config import Settings
from cs_orchestrator.knowledge import KnowledgeBase
from cs_orchestrator.llm import classify_with_llm
from cs_orchestrator.memory import MemoryStore
from cs_orchestrator.routing import classify_deterministic
from cs_orchestrator.schemas import (
    ComplianceDecision,
    EscalationDecision,
    HumanReviewDecision,
    IntentResult,
    KnowledgeResult,
    OrchestratorResponse,
    ResolutionPlan,
    ToolCallRecord,
)
from cs_orchestrator.state import GraphState
from cs_orchestrator.tools import MockEnterpriseTools

HIGH_RISK_INTENTS = {"fraud_or_dispute", "lost_or_stolen_card"}


class AgentContext:
    def __init__(
        self,
        *,
        settings: Settings,
        tools: MockEnterpriseTools,
        memory: MemoryStore,
        knowledge: KnowledgeBase,
        audit: AuditLogger,
    ) -> None:
        self.settings = settings
        self.tools = tools
        self.memory = memory
        self.knowledge = knowledge
        self.audit = audit


def _ids(state: GraphState) -> dict[str, str]:
    return {
        "session_id": state["session_id"],
        "thread_id": state["thread_id"],
        "customer_id": state["customer_id"],
    }


def load_context(ctx: AgentContext) -> Callable[[GraphState], dict[str, Any]]:
    def _node(state: GraphState) -> dict[str, Any]:
        conversation = [turn.model_dump(mode="json") for turn in ctx.memory.get_conversation(state["session_id"])]
        summary = ctx.memory.get_summary(state["customer_id"])
        ctx.memory.append_turn(state["session_id"], "customer", state["inquiry"])
        ctx.audit.log(
            **_ids(state),
            agent="memory",
            event_type="memory",
            payload={
                "conversation_turns": len(conversation),
                "summary": summary.model_dump(mode="json"),
            },
        )
        return {
            "conversation": conversation,
            "customer_summary": summary.model_dump(mode="json"),
            "tool_calls": [],
            "errors": [],
            "needs_escalation": False,
        }

    return _node


def intent_router(ctx: AgentContext) -> Callable[[GraphState], dict[str, Any]]:
    def _node(state: GraphState) -> dict[str, Any]:
        history = [turn["content"] for turn in state.get("conversation", [])]
        intent: IntentResult
        if ctx.settings.use_llm:
            try:
                intent = classify_with_llm(state["inquiry"], history, ctx.settings.openai_model)
            except Exception as exc:  # noqa: BLE001 - LLM is optional and must fail closed to rules
                ctx.audit.log(
                    **_ids(state),
                    agent="intent_router",
                    event_type="recovery",
                    payload={"reason": "llm_classification_failed", "error": str(exc)},
                )
                intent = classify_deterministic(state["inquiry"], history)
        else:
            intent = classify_deterministic(state["inquiry"], history)

        if intent.confidence < ctx.settings.confidence_threshold:
            intent = intent.model_copy(update={"suggested_route": "clarify"})

        ctx.audit.log(
            **_ids(state),
            agent="intent_router",
            event_type="decision",
            payload=intent.model_dump(mode="json"),
        )
        return {"intent": intent.model_dump(mode="json")}

    return _node


def knowledge_retrieval(ctx: AgentContext) -> Callable[[GraphState], dict[str, Any]]:
    def _node(state: GraphState) -> dict[str, Any]:
        intent = IntentResult.model_validate(state["intent"])
        result = ctx.knowledge.retrieve(state["inquiry"], intent=intent.intent)
        ctx.audit.log(
            **_ids(state),
            agent="knowledge_retrieval",
            event_type="decision",
            payload=result.model_dump(mode="json"),
        )
        return {"knowledge": result.model_dump(mode="json")}

    return _node


def _call_with_recovery(
    ctx: AgentContext,
    state: GraphState,
    tool_name: str,
    arguments: dict[str, Any],
) -> ToolCallRecord:
    record = ctx.tools.invoke(tool_name, arguments, attempt=1)
    ctx.audit.log(
        **_ids(state),
        agent="tool_resolution",
        event_type="tool_call",
        payload=record.model_dump(mode="json"),
    )
    if record.ok:
        return record

    ctx.audit.log(
        **_ids(state),
        agent="tool_resolution",
        event_type="recovery",
        payload={"tool_name": tool_name, "error": record.error, "retry": True},
    )
    retry = ctx.tools.invoke(tool_name, arguments, attempt=2)
    ctx.audit.log(
        **_ids(state),
        agent="tool_resolution",
        event_type="tool_call",
        payload=retry.model_dump(mode="json"),
    )
    return retry


def tool_resolution(ctx: AgentContext) -> Callable[[GraphState], dict[str, Any]]:
    def _node(state: GraphState) -> dict[str, Any]:
        intent = IntentResult.model_validate(state["intent"])
        knowledge = KnowledgeResult.model_validate(state["knowledge"])
        customer_id = state["customer_id"]
        entities = intent.entities
        calls: list[ToolCallRecord] = []
        plan: ResolutionPlan

        if intent.suggested_route == "knowledge" or intent.intent == "policy_question":
            message = (
                knowledge.summary
                if knowledge.sufficient
                else "I could not find a matching policy article. I can open a case or transfer you to a specialist."
            )
            plan = ResolutionPlan(
                action="answer_from_knowledge",
                customer_message=message,
                unresolved=not knowledge.sufficient,
                failure_reason=None if knowledge.sufficient else "knowledge_miss",
            )
        elif intent.intent == "speak_to_human":
            plan = ResolutionPlan(
                action="customer_requested_human",
                customer_message="I will transfer this conversation to a specialist.",
                unresolved=True,
            )
        elif intent.suggested_route == "clarify" or intent.intent == "unknown":
            plan = ResolutionPlan(
                action="clarify",
                customer_message="I need a bit more detail before I can safely act on this request.",
                unresolved=True,
                failure_reason="low_confidence",
            )
        else:
            if intent.intent in {"account_status", "payment_inquiry", "lost_or_stolen_card"}:
                calls.append(_call_with_recovery(ctx, state, "account_status", {"customer_id": customer_id}))
            if intent.intent in {"transaction_lookup", "fraud_or_dispute"}:
                calls.append(
                    _call_with_recovery(
                        ctx,
                        state,
                        "transaction_lookup",
                        {
                            "customer_id": customer_id,
                            "merchant": entities.get("merchant"),
                            "amount": entities.get("amount"),
                            "last4": entities.get("card_last4"),
                        },
                    )
                )
            if intent.intent in {"fraud_or_dispute", "lost_or_stolen_card"}:
                priority = "high"
                reason = "lost_or_stolen_card" if intent.intent == "lost_or_stolen_card" else "dispute"
                calls.append(
                    _call_with_recovery(
                        ctx,
                        state,
                        "case_creation",
                        {
                            "customer_id": customer_id,
                            "reason": reason,
                            "details": state["inquiry"],
                            "priority": priority,
                        },
                    )
                )

            failed = [call for call in calls if not call.ok]
            if failed:
                plan = ResolutionPlan(
                    action="tool_failure",
                    customer_message="A servicing system did not respond. I am escalating this so a specialist can finish it.",
                    tools_used=[call.tool_name for call in calls],
                    unresolved=True,
                    failure_reason=failed[-1].error,
                )
            else:
                plan = _plan_from_tools(intent, calls, knowledge)

        ctx.audit.log(
            **_ids(state),
            agent="tool_resolution",
            event_type="decision",
            payload=plan.model_dump(mode="json"),
        )
        return {
            "tool_calls": [call.model_dump(mode="json") for call in calls],
            "resolution": plan.model_dump(mode="json"),
        }

    return _node


def _plan_from_tools(
    intent: IntentResult,
    calls: list[ToolCallRecord],
    knowledge: KnowledgeResult,
) -> ResolutionPlan:
    by_name = {call.tool_name: call for call in calls}
    tools_used = [call.tool_name for call in calls]
    case_id = None
    if "case_creation" in by_name:
        case_id = by_name["case_creation"].result.get("case_id")

    if intent.intent == "account_status":
        account = by_name["account_status"].result
        message = (
            f"Your {account['product']} account is {account['status']}. "
            f"The current balance is ${account['current_balance']:.2f} and available credit is "
            f"${account['available_credit']:.2f}. Card ending {account['card_last4']}."
        )
        return ResolutionPlan(action="share_account_status", customer_message=message, tools_used=tools_used)

    if intent.intent == "payment_inquiry":
        account = by_name["account_status"].result
        message = (
            f"The minimum payment due is ${account['minimum_due']:.2f} on {account['due_date']}. "
            f"Past due amount: ${account['past_due_amount']:.2f}."
        )
        if knowledge.sufficient:
            message += f" Policy note: {knowledge.hits[0].title}."
        return ResolutionPlan(action="share_payment_details", customer_message=message, tools_used=tools_used)

    if intent.intent == "transaction_lookup":
        lookup = by_name["transaction_lookup"].result
        if lookup["match_count"] == 0:
            return ResolutionPlan(
                action="no_transactions_found",
                customer_message="I could not find a matching transaction. I can open a research case if you want.",
                tools_used=tools_used,
                unresolved=True,
                failure_reason="no_match",
            )
        lines = [
            f"{row['posted_at']}: {row['merchant']} ${row['amount']:.2f} ({row['status']})"
            for row in lookup["transactions"]
        ]
        return ResolutionPlan(
            action="share_transactions",
            customer_message="Here are the matching transactions: " + "; ".join(lines),
            tools_used=tools_used,
        )

    if intent.intent == "fraud_or_dispute":
        lookup = by_name["transaction_lookup"].result
        match_note = (
            f"I found {lookup['match_count']} matching transaction(s)."
            if lookup["match_count"]
            else "I could not confirm the transaction automatically."
        )
        return ResolutionPlan(
            action="open_dispute_case",
            customer_message=(
                f"{match_note} I drafted dispute case {case_id}. "
                "A specialist must confirm before any credit is issued."
            ),
            tools_used=tools_used,
            case_id=case_id,
        )

    if intent.intent == "lost_or_stolen_card":
        account = by_name["account_status"].result
        return ResolutionPlan(
            action="open_lost_card_case",
            customer_message=(
                f"I verified card ending {account['card_last4']} and opened case {case_id} "
                "to freeze the card. A specialist must approve the freeze."
            ),
            tools_used=tools_used,
            case_id=case_id,
        )

    return ResolutionPlan(
        action="unhandled_intent",
        customer_message="I could not complete this request automatically.",
        tools_used=tools_used,
        unresolved=True,
        failure_reason="unhandled_intent",
    )


def compliance_check(ctx: AgentContext) -> Callable[[GraphState], dict[str, Any]]:
    def _node(state: GraphState) -> dict[str, Any]:
        intent = IntentResult.model_validate(state["intent"])
        plan = ResolutionPlan.model_validate(state["resolution"])
        summary = state.get("customer_summary", {})
        reasons: list[str] = []
        redactions = ["full_pan", "ssn"]
        risk = intent.risk_hint
        amount = intent.entities.get("amount")

        if intent.confidence < ctx.settings.confidence_threshold:
            reasons.append("low_confidence_routing")
            risk = "medium" if risk == "low" else risk
        if intent.intent in HIGH_RISK_INTENTS:
            reasons.append("high_risk_servicing_action")
            risk = "high"
        if intent.intent == "fraud_or_dispute" and isinstance(amount, (int, float)):
            if float(amount) >= ctx.settings.high_risk_dispute_amount:
                reasons.append("dispute_amount_exceeds_threshold")
                risk = "high"
        if plan.unresolved:
            reasons.append(plan.failure_reason or "unresolved_request")
        if "fraud_watch" in summary.get("risk_flags", []):
            reasons.append("customer_on_fraud_watch")
            risk = "high"
        if "past_due" in summary.get("risk_flags", []) and intent.intent == "payment_inquiry":
            reasons.append("past_due_account")
            if risk == "low":
                risk = "medium"

        hitl_required = (
            intent.confidence < ctx.settings.confidence_threshold
            or risk == "high"
            or intent.intent in HIGH_RISK_INTENTS
        )
        allowed = plan.failure_reason != "tool_failure"
        decision = ComplianceDecision(
            allowed=allowed,
            risk_level=risk,  # type: ignore[arg-type]
            hitl_required=hitl_required,
            reasons=reasons,
            redactions=redactions,
            policy_notes=[
                "Do not disclose a full card number.",
                "High-risk actions require human confirmation before customer commitment.",
            ],
        )
        ctx.audit.log(
            **_ids(state),
            agent="compliance_check",
            event_type="decision",
            payload=decision.model_dump(mode="json"),
        )
        if hitl_required:
            ctx.audit.log(
                **_ids(state),
                agent="compliance_check",
                event_type="interrupt",
                payload={"reason": reasons, "risk_level": risk},
            )
        return {"compliance": decision.model_dump(mode="json"), "hitl_required": hitl_required}

    return _node


def human_review(ctx: AgentContext) -> Callable[[GraphState], dict[str, Any]]:
    def _node(state: GraphState) -> dict[str, Any]:
        if not state.get("hitl_required"):
            decision = HumanReviewDecision(approved=True, reviewer="system", note="HITL not required")
            return {"human_review": decision.model_dump(mode="json")}

        payload = {
            "type": "human_review",
            "customer_id": state["customer_id"],
            "inquiry": state["inquiry"],
            "intent": state["intent"],
            "resolution": state["resolution"],
            "compliance": state["compliance"],
            "prompt": "Approve this high-risk or low-confidence action?",
        }
        raw = interrupt(payload)
        if isinstance(raw, HumanReviewDecision):
            decision = raw
        elif isinstance(raw, dict):
            decision = HumanReviewDecision.model_validate(raw)
        elif isinstance(raw, bool):
            decision = HumanReviewDecision(approved=raw)
        else:
            decision = HumanReviewDecision(approved=str(raw).strip().lower() in {"y", "yes", "approve", "approved", "true"})

        ctx.audit.log(
            **_ids(state),
            agent="human_review",
            event_type="decision",
            payload=decision.model_dump(mode="json"),
        )
        return {"human_review": decision.model_dump(mode="json")}

    return _node


def route_after_review(state: GraphState) -> str:
    intent = IntentResult.model_validate(state["intent"])
    plan = ResolutionPlan.model_validate(state["resolution"])
    compliance = ComplianceDecision.model_validate(state["compliance"])
    review = HumanReviewDecision.model_validate(state["human_review"])
    if (
        intent.intent == "speak_to_human"
        or plan.unresolved
        or not compliance.allowed
        or not review.approved
    ):
        return "escalation"
    return "finalize"


def escalation_agent(ctx: AgentContext) -> Callable[[GraphState], dict[str, Any]]:
    def _node(state: GraphState) -> dict[str, Any]:
        intent = IntentResult.model_validate(state["intent"])
        plan = ResolutionPlan.model_validate(state["resolution"])
        review = HumanReviewDecision.model_validate(state.get("human_review") or {"approved": True})
        case_id = plan.case_id
        if not case_id:
            record = _call_with_recovery(
                ctx,
                state,
                "case_creation",
                {
                    "customer_id": state["customer_id"],
                    "reason": "escalation",
                    "details": state["inquiry"],
                    "priority": "high" if intent.risk_hint == "high" else "normal",
                },
            )
            calls = list(state.get("tool_calls", []))
            calls.append(record.model_dump(mode="json"))
            if record.ok:
                case_id = record.result.get("case_id")
        else:
            calls = list(state.get("tool_calls", []))

        if not review.approved:
            reason = "Human reviewer rejected the proposed action."
        elif intent.intent == "speak_to_human":
            reason = "Customer asked to speak with a person."
        elif plan.failure_reason:
            reason = f"Automated resolution stopped: {plan.failure_reason}."
        else:
            reason = "The request could not be completed inside automated policy."

        queue = "fraud-ops" if intent.intent in HIGH_RISK_INTENTS else "specialist-servicing"
        decision = EscalationDecision(
            required=True,
            queue=queue,
            reason=reason,
            case_id=case_id,
            customer_message=(
                f"I escalated this to {queue}"
                + (f" under case {case_id}." if case_id else ".")
                + " A specialist will follow up."
            ),
        )
        ctx.audit.log(
            **_ids(state),
            agent="escalation",
            event_type="decision",
            payload=decision.model_dump(mode="json"),
        )
        return {
            "escalation": decision.model_dump(mode="json"),
            "needs_escalation": True,
            "tool_calls": calls,
        }

    return _node


def finalize(ctx: AgentContext) -> Callable[[GraphState], dict[str, Any]]:
    def _node(state: GraphState) -> dict[str, Any]:
        intent = IntentResult.model_validate(state["intent"])
        knowledge = KnowledgeResult.model_validate(state["knowledge"]) if state.get("knowledge") else None
        compliance = ComplianceDecision.model_validate(state["compliance"])
        plan = ResolutionPlan.model_validate(state["resolution"])
        review = (
            HumanReviewDecision.model_validate(state["human_review"])
            if state.get("human_review")
            else None
        )
        escalation = (
            EscalationDecision.model_validate(state["escalation"])
            if state.get("escalation")
            else EscalationDecision(required=False)
        )
        tool_calls = [ToolCallRecord.model_validate(call) for call in state.get("tool_calls", [])]

        if escalation.required:
            status = "escalated"
            customer_message = escalation.customer_message or plan.customer_message
        elif plan.unresolved and intent.intent == "unknown":
            status = "needs_information"
            customer_message = plan.customer_message
        else:
            status = "resolved"
            customer_message = plan.customer_message

        summary = ctx.memory.update_summary(
            state["customer_id"],
            intent=intent.intent,
            resolution=status,
            case_id=plan.case_id or escalation.case_id,
            risk_flags=["hitl_review"] if state.get("hitl_required") else None,
        )
        ctx.memory.append_turn(state["session_id"], "agent", customer_message)
        response = OrchestratorResponse(
            session_id=state["session_id"],
            thread_id=state["thread_id"],
            customer_id=state["customer_id"],
            status=status,  # type: ignore[arg-type]
            intent=intent,
            knowledge=knowledge,
            tool_calls=tool_calls,
            compliance=compliance,
            escalation=escalation,
            human_review=review,
            customer_message=customer_message,
            audit_event_count=len(ctx.audit.events_for_thread(state["thread_id"])),
            memory_summary=summary,
        )
        ctx.audit.log(
            **_ids(state),
            agent="finalize",
            event_type="decision",
            payload={"status": status, "customer_message": customer_message},
        )
        response.audit_event_count = len(ctx.audit.events_for_thread(state["thread_id"]))
        return {"final_response": response.model_dump(mode="json")}

    return _node
