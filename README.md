# Multi-Agent Customer Service Resolution Orchestrator

LangGraph, Multi-Agent Orchestration, Tool Calling, Conversation & Long-Term Memory, Structured Outputs

A stateful servicing workflow for simulated credit-card and banking inquiries. Specialized agents route intent, retrieve policy knowledge, call mock enterprise tools, check compliance, pause for human review when needed, and escalate unresolved work. The default path is fully deterministic and runs without a paid LLM API key.

## Resume bullets

- Built a stateful multi-agent system using LangGraph to handle simulated credit-card and banking service inquiries end-to-end, with specialized agents for intent routing, knowledge retrieval, tool-based resolution, compliance checking, and escalation.
- Integrated mock enterprise tools (account status, transaction lookup, case creation) and both short-term conversation memory and long-term customer summary memory to support multi-turn interactions.
- Added human-in-the-loop interrupts for high-risk or low-confidence cases and enforced structured outputs (Pydantic) plus full audit logging of agent decisions and tool calls.
- Demonstrated reliable orchestration patterns, failure recovery, and clear agent boundaries relevant to regulated customer operations.

## Architecture

```
Customer inquiry
    -> load conversation + customer summary memory
    -> intent routing agent
    -> knowledge retrieval agent
    -> tool-based resolution agent
    -> compliance checking agent
    -> human review interrupt (high-risk or low-confidence)
    -> escalation agent when unresolved, rejected, or requested
    -> structured response + audit log + memory update
```

Agent boundaries:

| Agent | Responsibility |
| --- | --- |
| Intent router | Classify the inquiry, extract entities, assign confidence and route |
| Knowledge retrieval | Pull matching policy articles from `data/knowledge_base.json` |
| Tool resolution | Call account status, transaction lookup, and case creation |
| Compliance check | Enforce redaction, risk flags, and HITL policy |
| Human review | LangGraph `interrupt()` for high-risk or low-confidence cases |
| Escalation | Open or reuse a case and hand off to a specialist queue |

Memory:

- Short-term conversation memory is stored per `session_id`.
- Long-term customer summary memory is stored per `customer_id` and tracks recent intents, open cases, and risk flags.

The default classifier and tool planner are rule-based. If `OPENAI_API_KEY` is present and `CS_ORCHESTRATOR_USE_LLM=1`, intent routing can use an optional structured LLM path and falls back to deterministic routing on failure.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Run a sample inquiry

```bash
python -m cs_orchestrator --sample
python -m cs_orchestrator --list-samples
python -m cs_orchestrator --sample-id inq-fraud --approve
python -m cs_orchestrator --customer CUST-1001 --message "What is my current balance?" --json
```

High-risk samples such as fraud disputes and lost cards pause for human review. Resume from the CLI with `--approve` or `--reject`.

## FastAPI demo

```bash
uvicorn cs_orchestrator.api:app --reload --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000). The console lists the synthetic customers and sample inquiries, shows the resolution and audit trail, and lets a reviewer approve or reject a human-review interrupt.

The same console can be started in Docker:

```bash
docker build -t multi-agent-cs-orchestrator .
docker run --rm -p 8000:8000 multi-agent-cs-orchestrator
```

```bash
curl -s http://127.0.0.1:8000/v1/inquiries \
  -H 'Content-Type: application/json' \
  -d '{"customer_id":"CUST-1001","message":"What is my current credit card balance and available credit?"}'
```

If the response status is `awaiting_human`, resume with:

```bash
curl -s http://127.0.0.1:8000/v1/inquiries/<thread_id>/resume \
  -H 'Content-Type: application/json' \
  -d '{"approved": true, "reviewer": "demo"}'
```

## Tests

```bash
pytest
```

Coverage includes routing, mock tool calls, HITL interrupts, structured Pydantic outputs, audit logging, memory updates, and the FastAPI demo.

## Project layout

- `src/cs_orchestrator/` — graph, agents, tools, memory, CLI, and API
- `data/` — customers, accounts, transactions, knowledge base, sample inquiries
- `tests/` — routing, tools, HITL, structured output, and API checks
- `docs/implementation-notes.md` — design notes and operating constraints
- `logs/audit.jsonl` — created at runtime for decision and tool-call audit events

## License

MIT. See [LICENSE](LICENSE).
