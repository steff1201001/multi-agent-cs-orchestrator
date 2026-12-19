"""Mock enterprise tools for account servicing."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from cs_orchestrator.schemas import ToolCallRecord


class ToolExecutionError(RuntimeError):
    """Raised when a mock enterprise tool cannot complete."""


def mask_pan(pan: str) -> str:
    digits = "".join(ch for ch in pan if ch.isdigit())
    if len(digits) < 4:
        return "****"
    return f"****-****-****-{digits[-4:]}"


class MockEnterpriseTools:
    def __init__(self, data_dir: Path, *, fail_first_call: bool = False) -> None:
        self.data_dir = data_dir
        self.fail_first_call = fail_first_call
        self._failed_once = False
        self.accounts = self._load("accounts.json")
        self.transactions = self._load("transactions.json")
        self.cases: dict[str, dict[str, Any]] = {}
        self.calls: list[ToolCallRecord] = []

    def _load(self, name: str) -> Any:
        path = self.data_dir / name
        return json.loads(path.read_text(encoding="utf-8"))

    def _maybe_fail(self, tool_name: str) -> None:
        if self.fail_first_call and not self._failed_once:
            self._failed_once = True
            raise ToolExecutionError(f"{tool_name} timed out talking to the mock core system")

    def account_status(self, customer_id: str) -> dict[str, Any]:
        self._maybe_fail("account_status")
        account = self.accounts.get(customer_id)
        if not account:
            raise ToolExecutionError(f"No account found for {customer_id}")
        return {
            "customer_id": customer_id,
            "product": account["product"],
            "status": account["status"],
            "card_last4": account["card_last4"],
            "masked_pan": mask_pan(account["pan"]),
            "credit_limit": account["credit_limit"],
            "current_balance": account["current_balance"],
            "available_credit": account["available_credit"],
            "minimum_due": account["minimum_due"],
            "due_date": account["due_date"],
            "past_due_amount": account["past_due_amount"],
        }

    def transaction_lookup(
        self,
        customer_id: str,
        *,
        merchant: str | None = None,
        amount: float | None = None,
        last4: str | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        self._maybe_fail("transaction_lookup")
        rows = list(self.transactions.get(customer_id, []))
        if last4:
            rows = [row for row in rows if row["card_last4"] == last4]
        if merchant:
            needle = merchant.lower()
            rows = [row for row in rows if needle in row["merchant"].lower()]
        if amount is not None:
            rows = [row for row in rows if abs(float(row["amount"]) - float(amount)) < 0.01]
        rows = sorted(rows, key=lambda row: row["posted_at"], reverse=True)[:limit]
        return {
            "customer_id": customer_id,
            "match_count": len(rows),
            "transactions": rows,
        }

    def case_creation(
        self,
        customer_id: str,
        *,
        reason: str,
        details: str,
        priority: str = "normal",
    ) -> dict[str, Any]:
        self._maybe_fail("case_creation")
        if customer_id not in self.accounts:
            raise ToolExecutionError(f"Cannot open a case for unknown customer {customer_id}")
        case_id = f"CASE-{uuid.uuid4().hex[:8].upper()}"
        record = {
            "case_id": case_id,
            "customer_id": customer_id,
            "reason": reason,
            "details": details,
            "priority": priority,
            "status": "open",
        }
        self.cases[case_id] = record
        return record

    def invoke(self, tool_name: str, arguments: dict[str, Any], *, attempt: int = 1) -> ToolCallRecord:
        try:
            if tool_name == "account_status":
                result = self.account_status(arguments["customer_id"])
            elif tool_name == "transaction_lookup":
                result = self.transaction_lookup(
                    arguments["customer_id"],
                    merchant=arguments.get("merchant"),
                    amount=arguments.get("amount"),
                    last4=arguments.get("last4"),
                    limit=int(arguments.get("limit", 5)),
                )
            elif tool_name == "case_creation":
                result = self.case_creation(
                    arguments["customer_id"],
                    reason=arguments["reason"],
                    details=arguments["details"],
                    priority=arguments.get("priority", "normal"),
                )
            else:
                raise ToolExecutionError(f"Unknown tool {tool_name}")
            record = ToolCallRecord(
                tool_name=tool_name,  # type: ignore[arg-type]
                arguments=arguments,
                ok=True,
                result=result,
                attempt=attempt,
                recovered=attempt > 1,
            )
        except Exception as exc:  # noqa: BLE001 - tool boundary converts all failures
            record = ToolCallRecord(
                tool_name=tool_name,  # type: ignore[arg-type]
                arguments=arguments,
                ok=False,
                error=str(exc),
                attempt=attempt,
            )
        self.calls.append(record)
        return record
