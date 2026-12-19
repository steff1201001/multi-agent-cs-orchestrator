"""High-level runner around the compiled LangGraph workflow."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langgraph.types import Command

from cs_orchestrator.agents.nodes import AgentContext
from cs_orchestrator.audit import AuditLogger
from cs_orchestrator.config import Settings
from cs_orchestrator.graph import build_graph
from cs_orchestrator.knowledge import KnowledgeBase
from cs_orchestrator.memory import MemoryStore
from cs_orchestrator.schemas import HumanReviewDecision, InquiryRequest, OrchestratorResponse
from cs_orchestrator.tools import MockEnterpriseTools


@dataclass
class RunResult:
    status: str
    thread_id: str
    session_id: str
    response: OrchestratorResponse | None = None
    interrupt: dict[str, Any] | None = None

    def model_dump(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": self.status,
            "thread_id": self.thread_id,
            "session_id": self.session_id,
        }
        if self.response is not None:
            payload["response"] = self.response.model_dump(mode="json")
        if self.interrupt is not None:
            payload["interrupt"] = self.interrupt
        return payload


class Orchestrator:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        fail_first_tool_call: bool = False,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.settings.runtime_dir.mkdir(parents=True, exist_ok=True)
        customers = json.loads((self.settings.data_dir / "customers.json").read_text(encoding="utf-8"))
        self.tools = MockEnterpriseTools(self.settings.data_dir, fail_first_call=fail_first_tool_call)
        self.memory = MemoryStore(self.settings.runtime_dir, customers)
        self.knowledge = KnowledgeBase(self.settings.data_dir)
        self.audit = AuditLogger(self.settings.audit_log_path)
        self.ctx = AgentContext(
            settings=self.settings,
            tools=self.tools,
            memory=self.memory,
            knowledge=self.knowledge,
            audit=self.audit,
        )
        self.graph = build_graph(self.ctx)
        self.customers = customers

    def load_sample_inquiries(self) -> list[dict[str, Any]]:
        path = self.settings.data_dir / "sample_inquiries.json"
        return json.loads(path.read_text(encoding="utf-8"))["inquiries"]

    def run(
        self,
        customer_id: str,
        message: str,
        *,
        session_id: str | None = None,
        thread_id: str | None = None,
    ) -> RunResult:
        request = InquiryRequest(customer_id=customer_id, message=message, session_id=session_id)
        session = request.session_id or f"sess-{uuid.uuid4().hex[:10]}"
        thread = thread_id or f"thread-{uuid.uuid4().hex[:10]}"
        config = {"configurable": {"thread_id": thread}}
        result = self.graph.invoke(
            {
                "session_id": session,
                "thread_id": thread,
                "customer_id": request.customer_id,
                "inquiry": request.message,
            },
            config=config,
        )
        return self._to_run_result(result, thread_id=thread, session_id=session)

    def resume(
        self,
        thread_id: str,
        decision: HumanReviewDecision | dict[str, Any] | bool,
        *,
        session_id: str | None = None,
    ) -> RunResult:
        config = {"configurable": {"thread_id": thread_id}}
        if isinstance(decision, HumanReviewDecision):
            payload: Any = decision.model_dump()
        else:
            payload = decision
        result = self.graph.invoke(Command(resume=payload), config=config)
        snapshot = self.graph.get_state(config)
        session = session_id or snapshot.values.get("session_id") or "unknown-session"
        return self._to_run_result(result, thread_id=thread_id, session_id=session)

    def _to_run_result(self, result: dict[str, Any], *, thread_id: str, session_id: str) -> RunResult:
        interrupt_payload = _extract_interrupt(result)
        if interrupt_payload is not None:
            return RunResult(
                status="awaiting_human",
                thread_id=thread_id,
                session_id=session_id,
                interrupt=interrupt_payload,
            )
        response = OrchestratorResponse.model_validate(result["final_response"])
        return RunResult(
            status=response.status,
            thread_id=thread_id,
            session_id=session_id,
            response=response,
        )


def _extract_interrupt(result: Any) -> dict[str, Any] | None:
    interrupts = None
    if isinstance(result, dict):
        interrupts = result.get("__interrupt__")
    elif hasattr(result, "interrupts"):
        interrupts = result.interrupts
        result = getattr(result, "value", result)
    if not interrupts:
        return None
    first = interrupts[0]
    value = getattr(first, "value", first)
    if isinstance(value, dict):
        return value
    return {"prompt": str(value)}


def default_orchestrator(data_dir: Path | None = None) -> Orchestrator:
    settings = Settings.from_env(data_dir=data_dir)
    return Orchestrator(settings)
