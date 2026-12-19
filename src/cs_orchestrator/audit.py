"""Append-only audit logging for agent decisions and tool calls."""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Any

from cs_orchestrator.schemas import AuditEvent


class AuditLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._events: list[AuditEvent] = []

    def log(
        self,
        *,
        session_id: str,
        thread_id: str,
        customer_id: str,
        agent: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> AuditEvent:
        event = AuditEvent(
            event_id=str(uuid.uuid4()),
            session_id=session_id,
            thread_id=thread_id,
            customer_id=customer_id,
            agent=agent,
            event_type=event_type,  # type: ignore[arg-type]
            payload=payload or {},
        )
        line = event.model_dump_json()
        with self._lock:
            self._events.append(event)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        return event

    def events_for_thread(self, thread_id: str) -> list[AuditEvent]:
        with self._lock:
            return [event for event in self._events if event.thread_id == thread_id]

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows
