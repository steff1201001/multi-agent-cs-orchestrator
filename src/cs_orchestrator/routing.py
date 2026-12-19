"""Deterministic intent routing used when no LLM key is configured."""

from __future__ import annotations

import re
from typing import Any

from cs_orchestrator.schemas import IntentResult

AMOUNT_RE = re.compile(r"\$?\s*(\d+(?:\.\d{1,2})?)")
LAST4_RE = re.compile(r"(?:ending in|last four|last 4|card)\s*(\d{4})", re.I)
CUSTOMER_RE = re.compile(r"\bCUST-\d{4}\b", re.I)

INTENT_RULES: list[tuple[str, list[str], float, str, str]] = [
    (
        "lost_or_stolen_card",
        ["lost my card", "lost card", "stolen card", "card was stolen", "freeze my card", "misplaced my card"],
        0.94,
        "tools",
        "high",
    ),
    (
        "fraud_or_dispute",
        [
            "unauthorized",
            "didn't make",
            "did not make",
            "don't recognize",
            "do not recognize",
            "fraud",
            "dispute",
            "charge i didn't",
        ],
        0.92,
        "tools",
        "high",
    ),
    (
        "speak_to_human",
        ["speak to a human", "talk to a person", "supervisor", "representative", "real person", "complaint"],
        0.90,
        "escalate",
        "medium",
    ),
    (
        "transaction_lookup",
        ["transaction", "transactions", "charge", "purchase", "statement", "merchant", "posted"],
        0.86,
        "tools",
        "low",
    ),
    (
        "payment_inquiry",
        ["payment due", "due date", "minimum due", "make a payment", "pay my bill", "past due"],
        0.88,
        "tools",
        "medium",
    ),
    (
        "account_status",
        ["balance", "available credit", "credit limit", "account status", "how much do i owe", "open account"],
        0.90,
        "tools",
        "low",
    ),
    (
        "policy_question",
        ["apr", "interest rate", "annual fee", "late fee", "hours", "how do i", "policy", "what is the fee"],
        0.84,
        "knowledge",
        "low",
    ),
]


def extract_entities(message: str) -> dict[str, Any]:
    entities: dict[str, Any] = {}
    customer_match = CUSTOMER_RE.search(message)
    if customer_match:
        entities["customer_id"] = customer_match.group(0).upper()
    last4_match = LAST4_RE.search(message)
    if last4_match:
        entities["card_last4"] = last4_match.group(1)
    amounts = [float(match.group(1)) for match in AMOUNT_RE.finditer(message.replace(",", ""))]
    if amounts:
        entities["amount"] = amounts[0]
    merchant_match = re.search(r"(?:at|from|merchant)\s+([A-Z][A-Za-z0-9&' ]{2,40})", message)
    if merchant_match:
        entities["merchant"] = merchant_match.group(1).strip()
    return entities


def classify_deterministic(message: str, history: list[str] | None = None) -> IntentResult:
    text = message.lower().strip()
    history_text = " ".join(history or []).lower()
    entities = extract_entities(message)

    if not text:
        return IntentResult(
            intent="unknown",
            confidence=0.10,
            entities=entities,
            rationale="The inquiry was empty.",
            suggested_route="clarify",
            risk_hint="medium",
        )

    best: tuple[str, float, str, str, str] | None = None
    for intent, phrases, confidence, route, risk in INTENT_RULES:
        hits = [phrase for phrase in phrases if phrase in text]
        if not hits:
            continue
        score = min(0.98, confidence + 0.02 * (len(hits) - 1))
        if best is None or score > best[1]:
            best = (intent, score, route, risk, hits[0])

    if best is None and history_text:
        follow_up_tokens = ["that charge", "the same card", "and the balance", "what about"]
        if any(token in text for token in follow_up_tokens):
            if "balance" in history_text or "available credit" in history_text:
                best = ("account_status", 0.72, "tools", "low", "follow-up")
            elif "transaction" in history_text or "charge" in history_text:
                best = ("transaction_lookup", 0.72, "tools", "low", "follow-up")

    if best is None:
        weak_hits = sum(1 for token in ["card", "account", "bank", "payment"] if token in text)
        confidence = 0.42 if weak_hits else 0.22
        return IntentResult(
            intent="unknown",
            confidence=confidence,
            entities=entities,
            rationale="No specialized servicing intent matched with enough evidence.",
            suggested_route="clarify",
            risk_hint="medium",
        )

    intent, confidence, route, risk, phrase = best
    return IntentResult(
        intent=intent,  # type: ignore[arg-type]
        confidence=confidence,
        entities=entities,
        rationale=f"Matched deterministic phrase '{phrase}' for {intent}.",
        suggested_route=route,  # type: ignore[arg-type]
        risk_hint=risk,  # type: ignore[arg-type]
    )
