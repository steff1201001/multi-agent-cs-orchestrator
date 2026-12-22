"""FastAPI service and console UI for inquiry execution and HITL resume."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cs_orchestrator.runtime import Orchestrator
from cs_orchestrator.schemas import HumanReviewDecision, InquiryRequest

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Multi-Agent Customer Service Resolution Orchestrator",
    version="1.1.0",
)
orchestrator = Orchestrator()


class ResumeRequest(BaseModel):
    approved: bool
    reviewer: str = Field(default="api-reviewer", min_length=1, max_length=80)
    note: str | None = Field(default=None, max_length=500)
    session_id: str | None = Field(default=None, max_length=80)


@app.middleware("http")
async def reject_cross_site_writes(request: Request, call_next):
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        site = request.headers.get("sec-fetch-site")
        if site and site not in {"same-origin", "none"}:
            return JSONResponse({"detail": "Cross-site request refused."}, status_code=403)
    return await call_next(request)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/samples")
def samples() -> dict:
    return {"inquiries": orchestrator.load_sample_inquiries()}


@app.get("/v1/customers")
def customers() -> dict:
    rows = []
    for customer_id, record in orchestrator.customers.items():
        rows.append(
            {
                "customer_id": customer_id,
                "display_name": record.get("display_name", customer_id),
                "relationship_notes": record.get("relationship_notes", ""),
                "risk_flags": record.get("risk_flags") or [],
            }
        )
    return {"customers": rows}


@app.get("/v1/audit/{thread_id}")
def audit(thread_id: str) -> dict:
    if not thread_id.startswith("thread-") or len(thread_id) > 48 or "/" in thread_id:
        raise HTTPException(status_code=400, detail="Invalid thread id")
    events = [row for row in orchestrator.audit.read_all() if row.get("thread_id") == thread_id]
    return {"thread_id": thread_id, "events": events}


@app.post("/v1/inquiries")
def create_inquiry(request: InquiryRequest) -> dict:
    if len(request.message) > 2000:
        raise HTTPException(status_code=400, detail="Message exceeds maximum length.")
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


@app.get("/")
def console_ui() -> FileResponse:
    index = STATIC_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="Console UI is missing")
    return FileResponse(index)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
