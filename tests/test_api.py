from fastapi.testclient import TestClient

from cs_orchestrator import api


def test_health_and_sample_inquiry(orchestrator, monkeypatch):
    monkeypatch.setattr(api, "orchestrator", orchestrator)
    client = TestClient(api.app)
    health = client.get("/health")
    assert health.status_code == 200
    created = client.post(
        "/v1/inquiries",
        json={
            "customer_id": "CUST-1001",
            "message": "What is my current credit card balance and available credit?",
        },
    )
    assert created.status_code == 200
    payload = created.json()
    assert payload["status"] == "resolved"
    assert payload["response"]["intent"]["intent"] == "account_status"


def test_api_hitl_resume(orchestrator, monkeypatch):
    monkeypatch.setattr(api, "orchestrator", orchestrator)
    client = TestClient(api.app)
    created = client.post(
        "/v1/inquiries",
        json={"customer_id": "CUST-1001", "message": "I lost my card and need to freeze it."},
    )
    assert created.json()["status"] == "awaiting_human"
    thread_id = created.json()["thread_id"]
    resumed = client.post(
        f"/v1/inquiries/{thread_id}/resume",
        json={"approved": True, "reviewer": "api-test"},
    )
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "resolved"


def test_console_customers_and_audit(orchestrator, monkeypatch):
    monkeypatch.setattr(api, "orchestrator", orchestrator)
    client = TestClient(api.app)
    ui = client.get("/")
    assert ui.status_code == 200
    assert "Resolution Orchestrator" in ui.text

    customers = client.get("/v1/customers")
    assert customers.status_code == 200
    ids = {row["customer_id"] for row in customers.json()["customers"]}
    assert "CUST-1001" in ids

    created = client.post(
        "/v1/inquiries",
        json={
            "customer_id": "CUST-1001",
            "message": "What is my current credit card balance and available credit?",
        },
    )
    thread_id = created.json()["thread_id"]
    audit = client.get(f"/v1/audit/{thread_id}")
    assert audit.status_code == 200
    assert audit.json()["events"]
