from __future__ import annotations

from typing import Any


class RAGEvaluator:
    async def evaluate(self, query: str, answer: str, chunks: list[dict[str, Any]]) -> dict[str, float]:
        q_terms = set(query.lower().split())
        supporting_text = " ".join(chunk["text"].lower() for chunk in chunks)
        relevance = sum(1 for term in q_terms if term in supporting_text) / max(1, len(q_terms))

        faithfulness_hits = sum(1 for chunk in chunks if chunk["text"][:25].lower() in answer.lower())
        faithfulness = faithfulness_hits / max(1, len(chunks))

        token_usage = len(answer.split()) + sum(len(chunk["text"].split()) for chunk in chunks)
        return {
            "context_relevance": round(relevance, 3),
            "answer_faithfulness": round(faithfulness, 3),
            "token_usage": float(token_usage),
        }
