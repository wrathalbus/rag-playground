from __future__ import annotations

from collections import defaultdict
from typing import Any

from app.core.interfaces import BaseRetriever


def _tokenize(text: str) -> list[str]:
    return [word.strip(".,!?").lower() for word in text.split() if word.strip()]


class VectorRetriever(BaseRetriever):
    name = "vector"

    async def retrieve(self, query: str, top_k: int, context: dict[str, Any]) -> list[dict[str, Any]]:
        embedding = context["embedding"]
        vectorstore = context["vectorstore"]
        query_vector = (await embedding.embed([query]))[0]
        return await vectorstore.search(query_vector, top_k=top_k)


class BM25Retriever(BaseRetriever):
    name = "bm25"

    async def retrieve(self, query: str, top_k: int, context: dict[str, Any]) -> list[dict[str, Any]]:
        docs: list[dict[str, Any]] = context["documents"]
        q_tokens = _tokenize(query)
        scored = []
        for doc in docs:
            d_tokens = _tokenize(doc["text"])
            overlap = sum(1 for token in q_tokens if token in d_tokens)
            density = overlap / max(1, len(d_tokens))
            scored.append({**doc, "score": overlap + density})
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]


class HybridRetriever(BaseRetriever):
    name = "hybrid"

    async def retrieve(self, query: str, top_k: int, context: dict[str, Any]) -> list[dict[str, Any]]:
        bm25_weight = float(context.get("bm25_weight", 0.4))
        vector_weight = float(context.get("vector_weight", 0.6))
        bm25_docs = await BM25Retriever().retrieve(query, top_k=top_k * 2, context=context)
        vector_docs = await VectorRetriever().retrieve(query, top_k=top_k * 2, context=context)

        merged: dict[str, dict[str, Any]] = defaultdict(dict)
        for item in bm25_docs:
            merged[item["id"]] = {**item, "bm25_score": item["score"], "vector_score": 0.0}
        for item in vector_docs:
            if item["id"] not in merged:
                merged[item["id"]] = {**item, "bm25_score": 0.0, "vector_score": item["score"]}
            else:
                merged[item["id"]]["vector_score"] = item["score"]

        scored = []
        for item in merged.values():
            score = bm25_weight * item["bm25_score"] + vector_weight * item["vector_score"]
            scored.append({**item, "score": score})
        scored.sort(key=lambda row: row["score"], reverse=True)
        return scored[:top_k]


class GraphRetriever(BaseRetriever):
    name = "graph"

    async def retrieve(self, query: str, top_k: int, context: dict[str, Any]) -> list[dict[str, Any]]:
        docs: list[dict[str, Any]] = context["documents"]
        q_tokens = set(_tokenize(query))
        graph_scores = []
        for doc in docs:
            tokens = set(_tokenize(doc["text"]))
            relationship_strength = len(tokens.intersection(q_tokens))
            source_boost = 0.2 if "graph" in doc["source"] else 0.0
            graph_scores.append({**doc, "score": relationship_strength + source_boost})
        graph_scores.sort(key=lambda row: row["score"], reverse=True)
        return graph_scores[:top_k]


class PageIndexingRetriever(BaseRetriever):
    name = "page_indexing"

    async def retrieve(self, query: str, top_k: int, context: dict[str, Any]) -> list[dict[str, Any]]:
        docs: list[dict[str, Any]] = context["documents"]
        q_tokens = set(_tokenize(query))
        page_scores = []
        for doc in docs:
            tokens = set(_tokenize(doc["text"]))
            lexical = len(tokens.intersection(q_tokens))
            page_boost = 1 / max(1, doc.get("page", 1))
            page_scores.append({**doc, "score": lexical + page_boost})
        page_scores.sort(key=lambda row: row["score"], reverse=True)
        return page_scores[:top_k]
