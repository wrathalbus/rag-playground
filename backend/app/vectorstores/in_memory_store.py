"""
In-memory vector store implementation and adapter variants.

Contains InMemoryVectorStore class performing cosine similarity search,
along with empty adapters for FAISS, Chroma, Weaviate, and Pinecone.
"""
from __future__ import annotations

import logging
from typing import Any

from app.core.interfaces import BaseVectorStore

logger = logging.getLogger(__name__)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """
    Calculate the cosine similarity between two numeric vectors.

    Args:
        a (list[float]): First vector.
        b (list[float]): Second vector.

    Returns:
        float: Cosine similarity score in range [-1, 1], or 0.0 if a norm is zero.
    """
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class InMemoryVectorStore(BaseVectorStore):
    """
    Simple, synchronous InMemory Vector Store implementation.
    """
    name = "in_memory"

    def __init__(self) -> None:
        """
        Initialize an empty in-memory vector store database.
        """
        self._rows: list[dict[str, Any]] = []
        logger.debug("Initialized %s", self.__class__.__name__)

    async def add(self, vectors: list[list[float]], metadata: list[dict[str, Any]]) -> None:
        """
        Add a batch of vectors and metadata to the memory store.
        """
        logger.info("Adding %d items to %s", len(vectors), self.__class__.__name__)
        for vector, meta in zip(vectors, metadata):
            self._rows.append({"vector": vector, "metadata": meta})
        logger.debug("Total item count in store: %d", len(self._rows))

    async def search(self, query_vector: list[float], top_k: int) -> list[dict[str, Any]]:
        """
        Perform exhaustive (flat) cosine similarity search against stored vectors.
        """
        logger.debug("Searching %s for top_k=%d (stored count=%d)", self.__class__.__name__, top_k, len(self._rows))
        scored: list[dict[str, Any]] = []
        for row in self._rows:
            score = cosine_similarity(query_vector, row["vector"])
            scored.append({**row["metadata"], "score": float(score)})
        scored.sort(key=lambda item: item["score"], reverse=True)
        results = scored[:top_k]
        logger.info("%s search finished. Retrieved %d matches.", self.__class__.__name__, len(results))
        return results

    async def clear(self) -> None:
        """
        Remove all vectors and documents from the store.
        """
        logger.info("Clearing %s store", self.__class__.__name__)
        self._rows.clear()


class FaissVectorStoreAdapter(InMemoryVectorStore):
    """
    Adapter for FAISS vector store. Simulates index in-memory.
    """
    name = "faiss"


class ChromaVectorStoreAdapter(InMemoryVectorStore):
    """
    Adapter for ChromaDB. Simulates index in-memory.
    """
    name = "chroma"


class WeaviateVectorStoreAdapter(InMemoryVectorStore):
    """
    Adapter for Weaviate. Simulates index in-memory.
    """
    name = "weaviate"


class PineconeVectorStoreAdapter(InMemoryVectorStore):
    """
    Adapter for Pinecone. Simulates index in-memory.
    """
    name = "pinecone"
