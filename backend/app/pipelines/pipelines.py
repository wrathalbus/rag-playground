"""
Implementations of various RAG (Retrieval-Augmented Generation) pipelines.

Includes Simple RAG, Hybrid RAG, Graph RAG, Agentic RAG, and Page Indexing RAG.
All pipelines query a retriever to obtain matching documents, construct a
grounded context, format an LLM prompt, and run generation.
"""
from __future__ import annotations

import json
import logging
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

logger = logging.getLogger(__name__)


def _build_grounded_context(chunks: list[dict[str, Any]]) -> str:
    """
    Format a list of retrieved chunks into a single string block for prompt injection.

    Includes chunk ids so the model can reference them if needed.
    """
    context_str = "\n\n".join(f"[{chunk['id']}]\n{chunk['text']}" for chunk in chunks)
    logger.debug("Built grounded context with %d chunks", len(chunks))
    return context_str


def _build_llm_prompt(query: str, grounded_context: str) -> str:
    """
    Build the prompt instructing the LLM to write a grounded answer.
    """
    return (
        "You are a helpful assistant.\n\n"
        f"Question: {query}\n\n"
        "Grounded context (use only this information):\n"
        f"{grounded_context}\n\n"
        "Write a concise answer based only on the grounded context. "
        "If the context does not contain the answer, say you don't know."
    )


async def _ollama_generate(prompt: str, model: str) -> str:
    """
    Query the local Ollama instance for text generation.

    If Ollama is offline or unavailable, falls back to a clean mock response
    synthesized from the grounded context to ensure the pipeline runs successfully.
    """
    logger.debug("Sending prompt to Ollama model='%s'", model)
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
    request = urllib.request.Request(
        url="http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
            answer = str(data.get("response", "")).strip()
            logger.info("Ollama generation completed successfully.")
            return answer
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        logger.warning(
            "Ollama generation failed (Ollama may be offline or model '%s' not pulled): %s. "
            "Activating offline context-grounded fallback.",
            model,
            e,
        )
        # Attempt to synthesize a basic answer using sentences from the grounded context
        # to ensure the RAG pipeline remains functional and testable without Ollama running.
        if "Grounded context" in prompt:
            try:
                parts = prompt.split("Grounded context (use only this information):\n")
                if len(parts) > 1:
                    context_block = parts[1].split("Write a concise answer")[0].strip()
                    lines = [line.strip() for line in context_block.split("\n") if line.strip()]
                    clean_sentences = []
                    for line in lines:
                        if not line.startswith("[") and not line.endswith("]"):
                            clean_sentences.append(line)
                    
                    if clean_sentences:
                        synthesized_answer = (
                            "[Offline Fallback] Based on the retrieved context, "
                            + " ".join(clean_sentences)
                        )
                        logger.info("Generated offline context-aware fallback response.")
                        return synthesized_answer
            except Exception as parse_err:
                logger.error("Failed to parse prompt for fallback: %s", parse_err)
        
        return "LLM generation failed (Ollama unavailable and fallback could not synthesize context)."


class SimpleRAGPipeline(BaseRAGPipeline):
    """
    Standard Simple RAG Pipeline.

    Retrieves candidate chunks via Vector similarity search, builds a grounded context,
    and calls the LLM generator for a concise answer.
    """
    name = "simple_rag"

    async def run(self, query: str, config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        logger.info("Running '%s' pipeline for query: '%s'", self.name, query)
        retriever = config.get("retriever") or VectorRetriever()
        top_k = config.get("top_k", settings.default_top_k)
        
        logger.debug("Retrieving top_k=%d chunks using retriever=%s", top_k, retriever.name)
        chunks = await retriever.retrieve(query, top_k=top_k, context=context)
        
        n_context = int(config.get("n_context", 3))
        selected = chunks[:n_context]
        logger.info("Selected %d chunks for grounded context (total retrieved=%d)", len(selected), len(chunks))
        
        grounded_context = _build_grounded_context(selected)
        prompt = _build_llm_prompt(query, grounded_context)
        
        answer = await _ollama_generate(prompt, settings.ollama_llm_model)
        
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
    """
    Hybrid RAG Pipeline.

    Blends sparse keyword matching (BM25) with dense vector retriever scores before LLM generation.
    """
    name = "hybrid_rag"

    async def run(self, query: str, config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        logger.info("Running '%s' pipeline for query: '%s'", self.name, query)
        top_k = config.get("top_k", settings.default_top_k)
        
        chunks = await HybridRetriever().retrieve(query, top_k=top_k, context=context)
        n_context = int(config.get("n_context", 3))
        selected = chunks[:n_context]
        logger.info("Selected %d chunks for grounded context (total hybrid retrieved=%d)", len(selected), len(chunks))
        
        grounded_context = _build_grounded_context(selected)
        prompt = _build_llm_prompt(query, grounded_context)
        
        answer = await _ollama_generate(prompt, settings.ollama_llm_model)
        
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
    """
    Knowledge Graph-guided RAG Pipeline.

    Uses node relationships, entity links, and source boosts to fetch connected facts.
    """
    name = "graph_rag"

    async def run(self, query: str, config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        logger.info("Running '%s' pipeline for query: '%s'", self.name, query)
        top_k = config.get("top_k", settings.default_top_k)
        
        chunks = await GraphRetriever().retrieve(query, top_k=top_k, context=context)
        n_context = int(config.get("n_context", 3))
        selected = chunks[:n_context]
        logger.info("Selected %d chunks for grounded context (total graph retrieved=%d)", len(selected), len(chunks))
        
        grounded_context = _build_grounded_context(selected)
        prompt = _build_llm_prompt(query, grounded_context)
        
        answer = await _ollama_generate(prompt, settings.ollama_llm_model)
        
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
    """
    Agentic RAG Pipeline.

    Decomposes the main query into smaller sub-queries, executes retrievals for each
    sub-query, dedups and ranks the combined results, and then calls the LLM generator.
    """
    name = "agentic_rag"

    def __init__(self) -> None:
        self.agent = QueryPlanningAgent()

    async def run(self, query: str, config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        logger.info("Running '%s' pipeline for query: '%s'", self.name, query)
        top_k = config.get("top_k", settings.default_top_k)
        
        sub_queries = await self.agent.decompose(query)
        logger.info("Decomposed query '%s' into sub-queries: %s", query, sub_queries)
        
        retrieved: list[dict[str, Any]] = []
        for sub_query in sub_queries:
            chunks = await HybridRetriever().retrieve(sub_query, top_k=max(1, top_k // 2), context=context)
            retrieved.extend(chunks)
            
        deduped = {chunk["id"]: chunk for chunk in retrieved}
        final_chunks = sorted(deduped.values(), key=lambda row: row["score"], reverse=True)[:top_k]
        
        n_context = int(config.get("n_context", 3))
        selected = final_chunks[:n_context]
        logger.info("Selected %d chunks for grounded context (total agentic retrieved=%d)", len(selected), len(final_chunks))
        
        grounded_context = _build_grounded_context(selected)
        prompt = _build_llm_prompt(query, grounded_context)
        
        answer = await _ollama_generate(prompt, settings.ollama_llm_model)
        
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
    """
    Page Indexing RAG Pipeline.

    Uses page aware boosters and lexical indices to rank source documents by local structures.
    """
    name = "page_indexing_rag"

    async def run(self, query: str, config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        logger.info("Running '%s' pipeline for query: '%s'", self.name, query)
        top_k = config.get("top_k", settings.default_top_k)
        
        chunks = await PageIndexingRetriever().retrieve(query, top_k=top_k, context=context)
        n_context = int(config.get("n_context", 3))
        selected = chunks[:n_context]
        logger.info("Selected %d chunks for grounded context (total page retrieved=%d)", len(selected), len(chunks))
        
        grounded_context = _build_grounded_context(selected)
        prompt = _build_llm_prompt(query, grounded_context)
        
        answer = await _ollama_generate(prompt, settings.ollama_llm_model)
        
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
