"""Small FastAPI demo for inquiry execution and HITL resume."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from cs_orchestrator.runtime import Orchestrator
from cs_orchestrator.schemas import HumanReviewDecision, InquiryRequest

app = FastAPI(
    title="Multi-Agent Customer Service Resolution Orchestrator",
    version="1.0.0",
)
orchestrator = Orchestrator()


class ResumeRequest(BaseModel):
    approved: bool
    reviewer: str = "api-reviewer"
    note: str | None = None
    session_id: str | None = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/samples")
def samples() -> dict:
    return {"inquiries": orchestrator.load_sample_inquiries()}


@app.post("/v1/inquiries")
def create_inquiry(request: InquiryRequest) -> dict:
    result = orchestrator.run(
        request.customer_id,
        request.message,
        session_id=request.session_id,
    )
    return result.model_dump()


@app.post("/v1/inquiries/{thread_id}/resume")
def resume_inquiry(thread_id: str, request: ResumeRequest) -> dict:
    try:
        result = orchestrator.resume(
            thread_id,
            HumanReviewDecision(
                approved=request.approved,
                reviewer=request.reviewer,
                note=request.note,
            ),
            session_id=request.session_id,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result.model_dump()
