"""CLI demo for running simulated servicing inquiries end to end."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from cs_orchestrator.runtime import Orchestrator, RunResult
from cs_orchestrator.schemas import HumanReviewDecision


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the multi-agent customer service orchestrator.",
    )
    parser.add_argument("--customer", help="Customer id, for example CUST-1001")
    parser.add_argument("--message", help="Customer inquiry text")
    parser.add_argument("--session", help="Existing session id for multi-turn memory")
    parser.add_argument("--sample", action="store_true", help="Run the first sample inquiry")
    parser.add_argument("--sample-id", help="Run a specific sample inquiry id")
    parser.add_argument("--list-samples", action="store_true", help="Print sample inquiries")
    parser.add_argument("--approve", action="store_true", help="Auto-approve a HITL interrupt")
    parser.add_argument("--reject", action="store_true", help="Auto-reject a HITL interrupt")
    parser.add_argument("--interactive", action="store_true", help="Prompt for HITL decisions")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    return parser


def _print_result(result: RunResult, as_json: bool) -> None:
    payload = result.model_dump()
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    print(f"status: {result.status}")
    print(f"session: {result.session_id}")
    print(f"thread: {result.thread_id}")
    if result.interrupt:
        print("interrupt:")
        print(json.dumps(result.interrupt, indent=2))
        return
    assert result.response is not None
    print(f"intent: {result.response.intent.intent} ({result.response.intent.confidence:.2f})")
    print(f"message: {result.response.customer_message}")
    if result.response.tool_calls:
        print("tools:")
        for call in result.response.tool_calls:
            status = "ok" if call.ok else f"error: {call.error}"
            print(f"  - {call.tool_name} [{status}]")
    if result.response.escalation and result.response.escalation.required:
        print(f"escalation: {result.response.escalation.queue} / {result.response.escalation.case_id}")


def _resolve_interrupt(orchestrator: Orchestrator, result: RunResult, args: argparse.Namespace) -> RunResult:
    if result.status != "awaiting_human":
        return result
    if args.approve:
        decision = HumanReviewDecision(approved=True, reviewer="cli", note="CLI auto-approve")
    elif args.reject:
        decision = HumanReviewDecision(approved=False, reviewer="cli", note="CLI auto-reject")
    elif args.interactive:
        _print_result(result, as_json=False)
        answer = input("Approve this action? [y/N]: ").strip().lower()
        decision = HumanReviewDecision(approved=answer in {"y", "yes"}, reviewer="cli-interactive")
    else:
        return result
    return orchestrator.resume(result.thread_id, decision, session_id=result.session_id)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    orchestrator = Orchestrator()

    if args.list_samples:
        samples = orchestrator.load_sample_inquiries()
        print(json.dumps(samples, indent=2))
        return 0

    customer_id = args.customer
    message = args.message
    if args.sample or args.sample_id:
        samples = orchestrator.load_sample_inquiries()
        chosen: dict[str, Any] | None
        if args.sample_id:
            chosen = next((row for row in samples if row["id"] == args.sample_id), None)
            if chosen is None:
                print(f"Unknown sample id: {args.sample_id}", file=sys.stderr)
                return 1
        else:
            chosen = samples[0]
        customer_id = chosen["customer_id"]
        message = chosen["message"]
        print(f"Running sample {chosen['id']}: {message}")

    if not customer_id or not message:
        print("Provide --customer and --message, or use --sample.", file=sys.stderr)
        return 1

    result = orchestrator.run(customer_id, message, session_id=args.session)
    result = _resolve_interrupt(orchestrator, result, args)
    _print_result(result, as_json=args.json)
    if result.status == "awaiting_human":
        print("Human review required. Re-run with --approve, --reject, or --interactive.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
