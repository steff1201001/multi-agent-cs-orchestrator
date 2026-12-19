def test_high_risk_dispute_interrupts_for_human_review(orchestrator):
    result = orchestrator.run(
        "CUST-1003",
        "I did not make the $642.19 unauthorized charge at Lumen Hotel. Please dispute it.",
    )
    assert result.status == "awaiting_human"
    assert result.interrupt is not None
    assert result.interrupt["type"] == "human_review"
    assert result.interrupt["compliance"]["hitl_required"] is True
    assert result.response is None


def test_hitl_approval_completes_dispute(orchestrator):
    paused = orchestrator.run(
        "CUST-1003",
        "I did not make the $642.19 unauthorized charge at Lumen Hotel. Please dispute it.",
    )
    resumed = orchestrator.resume(
        paused.thread_id,
        {"approved": True, "reviewer": "qa", "note": "Customer verified"},
        session_id=paused.session_id,
    )
    assert resumed.status == "resolved"
    assert resumed.response is not None
    assert resumed.response.human_review is not None
    assert resumed.response.human_review.approved is True
    assert any(call.tool_name == "case_creation" for call in resumed.response.tool_calls)


def test_hitl_rejection_escalates(orchestrator):
    paused = orchestrator.run("CUST-1001", "I lost my card and need to freeze it.")
    assert paused.status == "awaiting_human"
    resumed = orchestrator.resume(
        paused.thread_id,
        {"approved": False, "reviewer": "qa", "note": "Need callback verification"},
        session_id=paused.session_id,
    )
    assert resumed.status == "escalated"
    assert resumed.response is not None
    assert resumed.response.escalation is not None
    assert resumed.response.escalation.required is True


def test_low_confidence_inquiry_interrupts(orchestrator):
    result = orchestrator.run("CUST-1001", "Something feels off with my stuff lately.")
    assert result.status == "awaiting_human"
    assert result.interrupt is not None
    assert result.interrupt["intent"]["intent"] == "unknown"
