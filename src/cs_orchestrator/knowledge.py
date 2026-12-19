"""Keyword knowledge retrieval over the simulated policy corpus."""

from __future__ import annotations

import json
import re
from pathlib import Path

from cs_orchestrator.schemas import KnowledgeHit, KnowledgeResult

TOKEN_RE = re.compile(r"[a-z0-9$]+")


def tokenize(text: str) -> set[str]:
    return set(TOKEN_RE.findall(text.lower()))


class KnowledgeBase:
    def __init__(self, data_dir: Path) -> None:
        payload = json.loads((data_dir / "knowledge_base.json").read_text(encoding="utf-8"))
        self.articles = payload["articles"]

    def retrieve(self, query: str, *, intent: str | None = None, limit: int = 3) -> KnowledgeResult:
        query_tokens = tokenize(query)
        scored: list[KnowledgeHit] = []
        for article in self.articles:
            article_tokens = tokenize(
                " ".join([article["title"], article["body"], " ".join(article.get("tags", []))])
            )
            overlap = query_tokens & article_tokens
            score = float(len(overlap))
            if intent and intent in article.get("intents", []):
                score += 2.5
            if score <= 0:
                continue
            snippet = article["body"][:240].rstrip()
            scored.append(
                KnowledgeHit(
                    article_id=article["id"],
                    title=article["title"],
                    snippet=snippet,
                    score=round(score, 2),
                )
            )
        scored.sort(key=lambda hit: hit.score, reverse=True)
        hits = scored[:limit]
        if hits:
            summary = " ".join(f"{hit.title}: {hit.snippet}" for hit in hits[:2])
        else:
            summary = "No matching policy article was found for this inquiry."
        return KnowledgeResult(
            query=query,
            hits=hits,
            summary=summary,
            sufficient=bool(hits),
        )
