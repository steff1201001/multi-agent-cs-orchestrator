from cs_orchestrator.routing import classify_deterministic


def test_routes_balance_inquiry_to_account_status():
    result = classify_deterministic("What is my current credit card balance and available credit?")
    assert result.intent == "account_status"
    assert result.suggested_route == "tools"
    assert result.confidence >= 0.6
    assert result.source == "deterministic"


def test_routes_transaction_lookup():
    result = classify_deterministic(
        "Can you look up my recent transactions, including the charge at Northstar Grocers?"
    )
    assert result.intent == "transaction_lookup"
    assert result.entities.get("merchant") == "Northstar Grocers"


def test_routes_fraud_as_high_risk():
    result = classify_deterministic(
        "I did not make the $642.19 unauthorized charge at Lumen Hotel. Please dispute it."
    )
    assert result.intent == "fraud_or_dispute"
    assert result.risk_hint == "high"
    assert result.entities.get("amount") == 642.19


def test_routes_policy_question_to_knowledge():
    result = classify_deterministic("What is the late fee and purchase APR policy?")
    assert result.intent == "policy_question"
    assert result.suggested_route == "knowledge"


def test_low_confidence_unknown_inquiry():
    result = classify_deterministic("Something feels off with my stuff lately.")
    assert result.intent == "unknown"
    assert result.confidence < 0.6
    assert result.suggested_route == "clarify"


def test_graph_routes_sample_balance_inquiry(orchestrator):
    result = orchestrator.run(
        "CUST-1001",
        "What is my current credit card balance and available credit?",
    )
    assert result.status == "resolved"
    assert result.response is not None
    assert result.response.intent.intent == "account_status"
    assert "1842.55" in result.response.customer_message
