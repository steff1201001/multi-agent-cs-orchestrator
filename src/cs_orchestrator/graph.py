"""LangGraph workflow wiring for the servicing agents."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from cs_orchestrator.agents.nodes import (
    AgentContext,
    compliance_check,
    escalation_agent,
    finalize,
    human_review,
    intent_router,
    knowledge_retrieval,
    load_context,
    route_after_review,
    tool_resolution,
)
from cs_orchestrator.state import GraphState


def build_graph(ctx: AgentContext, checkpointer: MemorySaver | None = None):
    builder = StateGraph(GraphState)
    builder.add_node("load_context", load_context(ctx))
    builder.add_node("intent_router", intent_router(ctx))
    builder.add_node("knowledge_retrieval", knowledge_retrieval(ctx))
    builder.add_node("tool_resolution", tool_resolution(ctx))
    builder.add_node("compliance_check", compliance_check(ctx))
    builder.add_node("human_review", human_review(ctx))
    builder.add_node("escalation", escalation_agent(ctx))
    builder.add_node("finalize", finalize(ctx))

    builder.add_edge(START, "load_context")
    builder.add_edge("load_context", "intent_router")
    builder.add_edge("intent_router", "knowledge_retrieval")
    builder.add_edge("knowledge_retrieval", "tool_resolution")
    builder.add_edge("tool_resolution", "compliance_check")
    builder.add_edge("compliance_check", "human_review")
    builder.add_conditional_edges(
        "human_review",
        route_after_review,
        {"escalation": "escalation", "finalize": "finalize"},
    )
    builder.add_edge("escalation", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer or MemorySaver())
