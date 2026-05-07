from __future__ import annotations

from typing import Any

from app.core.interfaces import BaseVectorStore


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class InMemoryVectorStore(BaseVectorStore):
    name = "in_memory"

    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []

    async def add(self, vectors: list[list[float]], metadata: list[dict[str, Any]]) -> None:
        for vector, meta in zip(vectors, metadata):
            self._rows.append({"vector": vector, "metadata": meta})

    async def search(self, query_vector: list[float], top_k: int) -> list[dict[str, Any]]:
        scored: list[dict[str, Any]] = []
        for row in self._rows:
            score = cosine_similarity(query_vector, row["vector"])
            scored.append({**row["metadata"], "score": float(score)})
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    async def clear(self) -> None:
        self._rows.clear()


class FaissVectorStoreAdapter(InMemoryVectorStore):
    name = "faiss"


class ChromaVectorStoreAdapter(InMemoryVectorStore):
    name = "chroma"


class WeaviateVectorStoreAdapter(InMemoryVectorStore):
    name = "weaviate"


class PineconeVectorStoreAdapter(InMemoryVectorStore):
    name = "pinecone"
