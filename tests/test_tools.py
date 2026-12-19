from cs_orchestrator.config import REPO_ROOT
from cs_orchestrator.tools import MockEnterpriseTools, mask_pan


def test_account_status_masks_pan():
    tools = MockEnterpriseTools(REPO_ROOT / "data")
    record = tools.invoke("account_status", {"customer_id": "CUST-1001"})
    assert record.ok
    assert record.result["card_last4"] == "1001"
    assert record.result["masked_pan"] == "****-****-****-1001"
    assert "4111111111111001" not in str(record.result)
    assert mask_pan("4111111111111001") == "****-****-****-1001"


def test_transaction_lookup_filters_merchant():
    tools = MockEnterpriseTools(REPO_ROOT / "data")
    record = tools.invoke(
        "transaction_lookup",
        {"customer_id": "CUST-1001", "merchant": "Northstar"},
    )
    assert record.ok
    assert record.result["match_count"] == 1
    assert record.result["transactions"][0]["merchant"] == "Northstar Grocers"


def test_case_creation_opens_case():
    tools = MockEnterpriseTools(REPO_ROOT / "data")
    record = tools.invoke(
        "case_creation",
        {
            "customer_id": "CUST-1003",
            "reason": "dispute",
            "details": "Unauthorized hotel charge",
            "priority": "high",
        },
    )
    assert record.ok
    assert record.result["case_id"].startswith("CASE-")
    assert record.result["status"] == "open"


def test_graph_account_status_calls_tool(orchestrator):
    result = orchestrator.run("CUST-1001", "Please share my account status and credit limit.")
    assert result.response is not None
    tool_names = [call.tool_name for call in result.response.tool_calls]
    assert "account_status" in tool_names
    assert result.response.tool_calls[0].ok


def test_tool_failure_recovers_on_retry(settings):
    from cs_orchestrator.runtime import Orchestrator

    orchestrator = Orchestrator(settings, fail_first_tool_call=True)
    result = orchestrator.run("CUST-1001", "What is my current balance?")
    assert result.status == "resolved"
    assert result.response is not None
    recovered = [call for call in result.response.tool_calls if call.tool_name == "account_status"]
    assert recovered
    assert recovered[0].ok
    assert recovered[0].recovered
    events = orchestrator.audit.events_for_thread(result.thread_id)
    assert any(event.event_type == "recovery" for event in events)
