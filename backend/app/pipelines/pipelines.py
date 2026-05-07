from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from app.core.config import settings

from app.agents.query_agent import QueryPlanningAgent
from app.core.interfaces import BaseRAGPipeline
from app.retrievers.retrievers import (
    BM25Retriever,
    GraphRetriever,
    HybridRetriever,
    PageIndexingRetriever,
    VectorRetriever,
)


def _build_grounded_context(chunks: list[dict[str, Any]]) -> str:
    # Include chunk ids so the model can reference them if needed.
    return "\n\n".join(f"[{chunk['id']}]\n{chunk['text']}" for chunk in chunks)


def _build_llm_prompt(query: str, grounded_context: str) -> str:
    return (
        "You are a helpful assistant.\n\n"
        f"Question: {query}\n\n"
        "Grounded context (use only this information):\n"
        f"{grounded_context}\n\n"
        "Write a concise answer based only on the grounded context. "
        "If the context does not contain the answer, say you don't know."
    )


async def _ollama_generate(prompt: str, model: str) -> str:
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
    request = urllib.request.Request(
        url="http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
            return str(data.get("response", "")).strip()
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return "LLM generation failed (Ollama unavailable or request error)."


class SimpleRAGPipeline(BaseRAGPipeline):
    name = "simple_rag"

    async def run(self, query: str, config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        retriever = config.get("retriever") or VectorRetriever()
        chunks = await retriever.retrieve(query, top_k=config["top_k"], context=context)
        n_context = int(config.get("n_context", 3))
        selected = chunks[:n_context]
        grounded_context = _build_grounded_context(selected)
        answer = await _ollama_generate(_build_llm_prompt(query, grounded_context), settings.ollama_llm_model)
        return {
            "answer": answer,
            "retrieved_chunks": chunks,
            "debug": {
                "strategy": "vector_similarity",
                "grounded_context": grounded_context,
                "used_chunk_ids": [chunk["id"] for chunk in selected],
                "n_context": n_context,
            },
        }


class HybridRAGPipeline(BaseRAGPipeline):
    name = "hybrid_rag"

    async def run(self, query: str, config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        chunks = await HybridRetriever().retrieve(query, top_k=config["top_k"], context=context)
        n_context = int(config.get("n_context", 3))
        selected = chunks[:n_context]
        grounded_context = _build_grounded_context(selected)
        answer = await _ollama_generate(_build_llm_prompt(query, grounded_context), settings.ollama_llm_model)
        return {
            "answer": answer,
            "retrieved_chunks": chunks,
            "debug": {
                "strategy": "bm25_plus_vector_weighted",
                "grounded_context": grounded_context,
                "used_chunk_ids": [chunk["id"] for chunk in selected],
                "n_context": n_context,
            },
        }


class GraphRAGPipeline(BaseRAGPipeline):
    name = "graph_rag"

    async def run(self, query: str, config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        chunks = await GraphRetriever().retrieve(query, top_k=config["top_k"], context=context)
        n_context = int(config.get("n_context", 3))
        selected = chunks[:n_context]
        grounded_context = _build_grounded_context(selected)
        answer = await _ollama_generate(_build_llm_prompt(query, grounded_context), settings.ollama_llm_model)
        return {
            "answer": answer,
            "retrieved_chunks": chunks,
            "debug": {
                "strategy": "entity_relationship_traversal",
                "grounded_context": grounded_context,
                "used_chunk_ids": [chunk["id"] for chunk in selected],
                "n_context": n_context,
            },
        }


class AgenticRAGPipeline(BaseRAGPipeline):
    name = "agentic_rag"

    def __init__(self) -> None:
        self.agent = QueryPlanningAgent()

    async def run(self, query: str, config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        sub_queries = await self.agent.decompose(query)
        retrieved: list[dict[str, Any]] = []
        for sub_query in sub_queries:
            chunks = await HybridRetriever().retrieve(sub_query, top_k=max(1, config["top_k"] // 2), context=context)
            retrieved.extend(chunks)
        deduped = {chunk["id"]: chunk for chunk in retrieved}
        final_chunks = sorted(deduped.values(), key=lambda row: row["score"], reverse=True)[: config["top_k"]]
        n_context = int(config.get("n_context", 3))
        selected = final_chunks[:n_context]
        grounded_context = _build_grounded_context(selected)
        answer = await _ollama_generate(_build_llm_prompt(query, grounded_context), settings.ollama_llm_model)
        return {
            "answer": answer,
            "retrieved_chunks": final_chunks,
            "debug": {
                "strategy": "query_decomposition",
                "sub_queries": sub_queries,
                "grounded_context": grounded_context,
                "used_chunk_ids": [chunk["id"] for chunk in selected],
                "n_context": n_context,
            },
        }


class PageIndexingRAGPipeline(BaseRAGPipeline):
    name = "page_indexing_rag"

    async def run(self, query: str, config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        chunks = await PageIndexingRetriever().retrieve(query, top_k=config["top_k"], context=context)
        n_context = int(config.get("n_context", 3))
        selected = chunks[:n_context]
        grounded_context = _build_grounded_context(selected)
        answer = await _ollama_generate(_build_llm_prompt(query, grounded_context), settings.ollama_llm_model)
        return {
            "answer": answer,
            "retrieved_chunks": chunks,
            "debug": {
                "strategy": "document_page_aware_ranking",
                "grounded_context": grounded_context,
                "used_chunk_ids": [chunk["id"] for chunk in selected],
                "n_context": n_context,
            },
        }
