from pydantic import ValidationError

from cs_orchestrator.schemas import IntentResult, OrchestratorResponse


def test_intent_result_rejects_invalid_confidence():
    try:
        IntentResult(
            intent="account_status",
            confidence=1.4,
            rationale="bad",
            suggested_route="tools",
        )
    except ValidationError:
        return
    raise AssertionError("IntentResult should reject confidence above 1.0")


def test_orchestrator_response_is_structured(orchestrator):
    result = orchestrator.run(
        "CUST-1001",
        "What is my current credit card balance and available credit?",
    )
    assert result.response is not None
    parsed = OrchestratorResponse.model_validate(result.response.model_dump())
    assert parsed.status == "resolved"
    assert parsed.intent.intent == "account_status"
    assert parsed.compliance is not None
    assert parsed.customer_message
    assert parsed.memory_summary is not None
    assert parsed.memory_summary.customer_id == "CUST-1001"


def test_audit_log_records_decisions_and_tool_calls(orchestrator):
    result = orchestrator.run(
        "CUST-1001",
        "Can you look up my recent transactions, including the charge at Northstar Grocers?",
    )
    assert result.response is not None
    events = orchestrator.audit.events_for_thread(result.thread_id)
    event_types = {event.event_type for event in events}
    agents = {event.agent for event in events}
    assert "decision" in event_types
    assert "tool_call" in event_types
    assert "intent_router" in agents
    assert "tool_resolution" in agents
    assert "compliance_check" in agents
    disk_rows = orchestrator.audit.read_all()
    assert disk_rows
    assert any(row["event_type"] == "tool_call" for row in disk_rows)


def test_short_term_and_long_term_memory_update(orchestrator):
    first = orchestrator.run(
        "CUST-1001",
        "What is my current credit card balance and available credit?",
        session_id="sess-memory",
    )
    second = orchestrator.run(
        "CUST-1001",
        "And what about my recent transactions?",
        session_id="sess-memory",
    )
    conversation = orchestrator.memory.get_conversation("sess-memory")
    summary = orchestrator.memory.get_summary("CUST-1001")
    assert first.response is not None
    assert second.response is not None
    assert len(conversation) >= 4
    assert "account_status" in summary.last_intents
    assert summary.last_resolution == second.response.status
