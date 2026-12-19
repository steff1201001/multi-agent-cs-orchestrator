"""Short-term conversation memory and long-term customer summary memory."""

from __future__ import annotations

import json
from pathlib import Path

from cs_orchestrator.schemas import ConversationTurn, CustomerSummary, utc_now


class MemoryStore:
    def __init__(self, runtime_dir: Path, customers: dict[str, dict]) -> None:
        self.runtime_dir = runtime_dir
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self._customers = customers
        self._conversations: dict[str, list[ConversationTurn]] = {}
        self._summaries: dict[str, CustomerSummary] = {}
        self._summary_path = self.runtime_dir / "customer_summaries.json"
        self._conversation_path = self.runtime_dir / "conversations.json"
        self._load()

    def _load(self) -> None:
        if self._summary_path.exists():
            raw = json.loads(self._summary_path.read_text(encoding="utf-8"))
            self._summaries = {
                customer_id: CustomerSummary.model_validate(payload)
                for customer_id, payload in raw.items()
            }
        if self._conversation_path.exists():
            raw = json.loads(self._conversation_path.read_text(encoding="utf-8"))
            self._conversations = {
                session_id: [ConversationTurn.model_validate(turn) for turn in turns]
                for session_id, turns in raw.items()
            }

    def persist(self) -> None:
        self._summary_path.write_text(
            json.dumps(
                {key: value.model_dump(mode="json") for key, value in self._summaries.items()},
                indent=2,
            ),
            encoding="utf-8",
        )
        self._conversation_path.write_text(
            json.dumps(
                {
                    key: [turn.model_dump(mode="json") for turn in turns]
                    for key, turns in self._conversations.items()
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def get_conversation(self, session_id: str) -> list[ConversationTurn]:
        return list(self._conversations.get(session_id, []))

    def append_turn(self, session_id: str, role: str, content: str) -> ConversationTurn:
        turn = ConversationTurn(role=role, content=content)  # type: ignore[arg-type]
        self._conversations.setdefault(session_id, []).append(turn)
        self.persist()
        return turn

    def get_summary(self, customer_id: str) -> CustomerSummary:
        if customer_id in self._summaries:
            return self._summaries[customer_id]
        profile = self._customers.get(customer_id, {})
        summary = CustomerSummary(
            customer_id=customer_id,
            display_name=profile.get("display_name", "Unknown customer"),
            relationship_notes=profile.get("relationship_notes", "No prior servicing notes."),
            risk_flags=list(profile.get("risk_flags", [])),
        )
        self._summaries[customer_id] = summary
        self.persist()
        return summary

    def update_summary(
        self,
        customer_id: str,
        *,
        intent: str,
        resolution: str,
        case_id: str | None = None,
        risk_flags: list[str] | None = None,
    ) -> CustomerSummary:
        summary = self.get_summary(customer_id)
        last_intents = (summary.last_intents + [intent])[-8:]
        open_cases = list(summary.open_cases)
        if case_id and case_id not in open_cases:
            open_cases.append(case_id)
        merged_flags = list(dict.fromkeys(summary.risk_flags + (risk_flags or [])))
        updated = summary.model_copy(
            update={
                "last_intents": last_intents,
                "open_cases": open_cases,
                "risk_flags": merged_flags,
                "last_resolution": resolution,
                "updated_at": utc_now(),
            }
        )
        self._summaries[customer_id] = updated
        self.persist()
        return updated
