# Implementation notes

These notes describe how the orchestrator is put together and why the default path does not need an LLM key.

## Why deterministic routing is the default

Portfolio reviewers and CI should be able to run the full graph without a paid model. Intent routing therefore starts with phrase and entity rules in `routing.py`. Confidence is explicit: strong phrase matches land above 0.8, weak banking language lands near 0.4, and unmatched text is `unknown`. Anything below `0.60` is treated as low confidence.

The optional LLM path is gated behind both `OPENAI_API_KEY` and `CS_ORCHESTRATOR_USE_LLM=1`. If that call fails, the intent agent writes a recovery audit event and falls back to the same deterministic classifier. Tool selection stays rule-based even when the LLM classifies intent, so mock enterprise behavior remains inspectable.

## Graph shape and agent boundaries

The compiled LangGraph workflow is linear until human review:

1. `load_context` reads short-term conversation turns and the long-term customer summary, then records the inbound customer message.
2. `intent_router` emits a Pydantic `IntentResult`.
3. `knowledge_retrieval` scores policy articles with token overlap plus an intent boost.
4. `tool_resolution` calls only the tools required by the routed intent.
5. `compliance_check` decides risk, redaction, and whether HITL is required.
6. `human_review` either no-ops or calls `interrupt()`.
7. Conditional routing sends rejected, unresolved, or customer-requested-human cases to `escalation`.
8. `finalize` validates an `OrchestratorResponse`, updates memory, and writes the closing audit event.

Each agent writes its own decision event. Tool calls are logged separately from decisions so an auditor can reconstruct both the plan and the enterprise interaction.

## Memory model

Short-term memory is a session transcript keyed by `session_id`. Follow-up questions can reuse that transcript; the deterministic router uses prior turns for light anaphora such as "that charge" or "what about".

Long-term memory is a customer summary keyed by `customer_id`. It stores display name, servicing notes, recent intents, open case ids, risk flags, and the last resolution. Seed risk flags such as `fraud_watch` and `past_due` come from `data/customers.json` and then persist under `data/runtime/`.

LangGraph checkpoints are kept separately in a `MemorySaver`, keyed by `thread_id`. Each inquiry gets its own thread so a paused HITL review cannot collide with the next customer message. Conversation continuity lives in the memory store, not in the checkpoint thread.

## Human-in-the-loop policy

The graph interrupts when any of the following is true:

- routing confidence is below 0.60
- the intent is `fraud_or_dispute` or `lost_or_stolen_card`
- compliance marks the case high risk, including fraud-watch customers

The interrupt payload includes the inquiry, intent, proposed resolution, and compliance decision. Resume accepts a `HumanReviewDecision`. Approval continues to finalization unless the plan is still unresolved. Rejection always escalates.

CLI users can pass `--approve` or `--reject`. The FastAPI demo exposes `/v1/inquiries/{thread_id}/resume`.

## Mock tools and failure recovery

The three enterprise tools are local and deterministic:

- `account_status` returns balances, due dates, and a masked PAN
- `transaction_lookup` filters by merchant, amount, or last four
- `case_creation` opens an in-memory case with a generated id

If a tool fails, the resolution agent retries once and records a recovery event. A second failure marks the plan unresolved and the case escalates. Tests force a first-call timeout with `fail_first_tool_call=True` to prove the retry path.

Full card numbers stay in the mock account file and are masked before they enter tool results or customer messages.

## Structured outputs and audit

Every agent boundary uses Pydantic models: intent, knowledge hits, tool records, compliance, human review, escalation, and the final response. `OrchestratorResponse` rejects a blank customer message. Audit events are appended to `logs/audit.jsonl` and also kept in memory for the current process so tests can assert on a single thread.

## Sample data

`data/sample_inquiries.json` covers balance, transactions, past-due payment, policy, fraud, lost card, human handoff, and a low-confidence utterance. Customer `CUST-1003` is on fraud watch, so even ordinary servicing for that profile is treated as high risk.

## Known limits

- Checkpoints are in-process only. Restarting the API drops paused HITL threads.
- The knowledge retriever is lexical, not embedding-based.
- Case records live in memory for the life of the process.
- This is a simulated servicing stack, not a production card processor integration.
