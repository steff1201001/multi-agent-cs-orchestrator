"""Optional LLM classification path used only when a key is configured."""

from __future__ import annotations

from cs_orchestrator.schemas import IntentResult


def classify_with_llm(message: str, history: list[str], model_name: str) -> IntentResult:
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model=model_name, temperature=0)
    structured = llm.with_structured_output(IntentResult)
    history_block = "\n".join(history[-6:]) if history else "(no prior turns)"
    prompt = (
        "Classify this simulated credit-card servicing inquiry.\n"
        "Return a structured IntentResult. Prefer the deterministic intent names.\n"
        f"Conversation history:\n{history_block}\n\n"
        f"Customer message:\n{message}"
    )
    result = structured.invoke(prompt)
    if isinstance(result, IntentResult):
        return result.model_copy(update={"source": "llm"})
    return IntentResult.model_validate(result).model_copy(update={"source": "llm"})
