"""
Retrieval algorithms used to fetch candidate document chunks.

Includes Vector Retriever, BM25 Retriever, Hybrid Retriever, Graph Retriever,
and Page Indexing Retriever.
"""
from __future__ import annotations

from collections import defaultdict
import logging
from typing import Any

from app.core.interfaces import BaseRetriever

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    """
    Tokenize a string by splitting on whitespace and cleaning punctuation.

    Args:
        text (str): Input text segment.

    Returns:
        list[str]: Cleaned lowercase tokens.
    """
    tokens = [word.strip(".,!?").lower() for word in text.split() if word.strip()]
    return tokens


class VectorRetriever(BaseRetriever):
    """
    Dense Vector Retriever.

    Generates embedding for the query and searches a vector store for similar items.
    """
    name = "vector"

    async def retrieve(self, query: str, top_k: int, context: dict[str, Any]) -> list[dict[str, Any]]:
        logger.debug("VectorRetriever retrieving top_k=%d for query='%s'", top_k, query)
        embedding = context["embedding"]
        vectorstore = context["vectorstore"]
        
        # Generate query vector
        query_vector = (await embedding.embed([query]))[0]
        
        # Query vector store
        results = await vectorstore.search(query_vector, top_k=top_k)
        logger.info("VectorRetriever found %d matches", len(results))
        return results


class BM25Retriever(BaseRetriever):
    """
    Sparse Lexical Retriever using a simple token-overlap heuristic.
    """
    name = "bm25"

    async def retrieve(self, query: str, top_k: int, context: dict[str, Any]) -> list[dict[str, Any]]:
        logger.debug("BM25Retriever retrieving top_k=%d for query='%s'", top_k, query)
        docs: list[dict[str, Any]] = context["documents"]
        q_tokens = _tokenize(query)
        logger.debug("Query tokens: %s", q_tokens)
        
        scored = []
        for doc in docs:
            d_tokens = _tokenize(doc["text"])
            overlap = sum(1 for token in q_tokens if token in d_tokens)
            density = overlap / max(1, len(d_tokens))
            score = overlap + density
            scored.append({**doc, "score": score})
            
        scored.sort(key=lambda item: item["score"], reverse=True)
        results = scored[:top_k]
        logger.info("BM25Retriever retrieved %d matches (highest score: %s)", len(results), results[0]["score"] if results else 0.0)
        return results


class HybridRetriever(BaseRetriever):
    """
    Hybrid Retriever.

    Performs parallel retrieval from BM25 and Vector retriever, normalization,
    and reciprocal/linear combination of relevance scores.
    """
    name = "hybrid"

    async def retrieve(self, query: str, top_k: int, context: dict[str, Any]) -> list[dict[str, Any]]:
        bm25_weight = float(context.get("bm25_weight", 0.4))
        vector_weight = float(context.get("vector_weight", 0.6))
        logger.debug("HybridRetriever blending: bm25_weight=%f, vector_weight=%f", bm25_weight, vector_weight)
        
        # Retrieve candidate lists in parallel (triggered via async tasks)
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
        results = scored[:top_k]
        logger.info("HybridRetriever blended %d distinct candidates into top_k=%d", len(merged), len(results))
        return results


class GraphRetriever(BaseRetriever):
    """
    Entity-Relationship-guided Knowledge Graph Retriever.
    
    Scores documents based on link overlap and source node properties.
    """
    name = "graph"

    async def retrieve(self, query: str, top_k: int, context: dict[str, Any]) -> list[dict[str, Any]]:
        logger.debug("GraphRetriever retrieving top_k=%d for query='%s'", top_k, query)
        docs: list[dict[str, Any]] = context["documents"]
        q_tokens = set(_tokenize(query))
        
        graph_scores = []
        for doc in docs:
            tokens = set(_tokenize(doc["text"]))
            relationship_strength = len(tokens.intersection(q_tokens))
            source_boost = 0.2 if "graph" in doc["source"] else 0.0
            score = relationship_strength + source_boost
            graph_scores.append({**doc, "score": score})
            
        graph_scores.sort(key=lambda row: row["score"], reverse=True)
        results = graph_scores[:top_k]
        logger.info("GraphRetriever finished with %d matches", len(results))
        return results


class PageIndexingRetriever(BaseRetriever):
    """
    Page Indexing Retriever.

    Applies dynamic boosts based on physical page order and document locality parameters.
    """
    name = "page_indexing"

    async def retrieve(self, query: str, top_k: int, context: dict[str, Any]) -> list[dict[str, Any]]:
        logger.debug("PageIndexingRetriever retrieving top_k=%d for query='%s'", top_k, query)
        docs: list[dict[str, Any]] = context["documents"]
        q_tokens = set(_tokenize(query))
        
        page_scores = []
        for doc in docs:
            tokens = set(_tokenize(doc["text"]))
            lexical = len(tokens.intersection(q_tokens))
            page_boost = 1 / max(1, doc.get("page", 1))
            score = lexical + page_boost
            page_scores.append({**doc, "score": score})
            
        page_scores.sort(key=lambda row: row["score"], reverse=True)
        results = page_scores[:top_k]
        logger.info("PageIndexingRetriever finished with %d matches", len(results))
        return results
