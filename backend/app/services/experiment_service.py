from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Any

from app.core.config import settings
from app.core.interfaces import BaseEmbedding, BaseRAGPipeline, BaseRetriever, BaseVectorStore
from app.core.registry import PluginRegistry
from app.core.schemas import ExperimentRequest, ExperimentResponse, RetrievedChunk
from app.data.sample_corpus import DOCUMENTS
from app.evaluators.metrics import RAGEvaluator
from app.retrievers.retrievers import VectorRetriever


@dataclass
class ExperimentDependencies:
    embeddings: PluginRegistry[BaseEmbedding]
    vectorstores: PluginRegistry[BaseVectorStore]
    retrievers: PluginRegistry[BaseRetriever]
    pipelines: PluginRegistry[BaseRAGPipeline]


class ExperimentService:
    def __init__(self, deps: ExperimentDependencies) -> None:
        self.deps = deps
        self.evaluator = RAGEvaluator()
        self._embedding_cache: dict[tuple[str, str], list[float]] = {}

    async def _prepare_index(self, embedding: BaseEmbedding, vectorstore: BaseVectorStore) -> float:
        start = time.perf_counter()
        texts = [doc["text"] for doc in DOCUMENTS]
        vectors = []
        for text in texts:
            cache_key = (embedding.name, text)
            if cache_key not in self._embedding_cache:
                self._embedding_cache[cache_key] = (await embedding.embed([text]))[0]
            vectors.append(self._embedding_cache[cache_key])
        if hasattr(vectorstore, "clear"):
            await vectorstore.clear()
        await vectorstore.add(vectors=vectors, metadata=DOCUMENTS)
        return (time.perf_counter() - start) * 1000

    @staticmethod
    def _strict_length_split(text: str, chunk_size: int) -> list[str]:
        return [text[i : i + chunk_size].strip() for i in range(0, len(text), chunk_size) if text[i : i + chunk_size].strip()]

    def _recursive_character_split(self, text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
        separators = ["\n\n", "\n", ". ", " "]

        def _split_to_units(piece: str, sep_index: int) -> list[str]:
            piece = piece.strip()
            if not piece:
                return []
            if len(piece) <= chunk_size:
                return [piece]
            if sep_index >= len(separators):
                return self._strict_length_split(piece, chunk_size)

            separator = separators[sep_index]
            parts = piece.split(separator)
            if len(parts) == 1:
                return _split_to_units(piece, sep_index + 1)

            units: list[str] = []
            for idx, part in enumerate(parts):
                part = part.strip()
                if not part:
                    continue
                if separator == ". " and idx < len(parts) - 1 and not part.endswith("."):
                    part = f"{part}."
                if len(part) <= chunk_size:
                    units.append(part)
                else:
                    units.extend(_split_to_units(part, sep_index + 1))
            return units

        units = _split_to_units(text, 0)
        if not units:
            return []

        merged: list[str] = []
        current = ""
        for unit in units:
            candidate = f"{current} {unit}".strip() if current else unit
            if len(candidate) <= chunk_size:
                current = candidate
                continue
            if current:
                merged.append(current)
            current = unit
        if current:
            merged.append(current)

        if chunk_overlap <= 0 or len(merged) <= 1:
            return merged

        with_overlap: list[str] = []
        for index, chunk in enumerate(merged):
            if index == 0:
                with_overlap.append(chunk)
                continue
            overlap_prefix = merged[index - 1][-chunk_overlap:].strip()
            candidate = f"{overlap_prefix} {chunk}".strip() if overlap_prefix else chunk
            with_overlap.append(candidate[:chunk_size].strip() if len(candidate) > chunk_size else candidate)
        return with_overlap

    def _chunk_input_text(
        self, text: str, chunk_size: int, chunk_overlap: int, strategy: str
    ) -> list[dict[str, Any]]:
        if not text.strip():
            return []

        if strategy == "strict_length":
            chunk_texts = self._strict_length_split(text, chunk_size)
        else:
            chunk_texts = self._recursive_character_split(text, chunk_size, chunk_overlap)

        chunks: list[dict[str, Any]] = []
        for index, chunk_text in enumerate(chunk_texts, start=1):
            chunks.append(
                {
                    "id": f"input-chunk-{index}",
                    "source": "user_input",
                    "page": index,
                    "text": chunk_text,
                }
            )
        return chunks

    async def _prepare_index_for_documents(
        self, embedding: BaseEmbedding, vectorstore: BaseVectorStore, documents: list[dict[str, Any]]
    ) -> float:
        start = time.perf_counter()
        texts = [doc["text"] for doc in documents]
        vectors = []
        for text in texts:
            cache_key = (embedding.name, text)
            if cache_key not in self._embedding_cache:
                self._embedding_cache[cache_key] = (await embedding.embed([text]))[0]
            vectors.append(self._embedding_cache[cache_key])
        if hasattr(vectorstore, "clear"):
            await vectorstore.clear()
        await vectorstore.add(vectors=vectors, metadata=documents)
        return (time.perf_counter() - start) * 1000

    async def run_experiment(self, request: ExperimentRequest) -> ExperimentResponse:
        start_total = time.perf_counter()
        embedding = self.deps.embeddings.get(request.embedding)
        vectorstore = self.deps.vectorstores.get(request.vectorstore)
        pipeline = self.deps.pipelines.get(request.pipeline)
        retriever_name = request.retriever or "vector"
        retriever = self.deps.retrievers.get(retriever_name)

        input_text = (request.input_text or "").strip()
        chunk_overlap = max(1, request.chunk_size // 4)
        documents = (
            self._chunk_input_text(
                input_text,
                chunk_size=request.chunk_size,
                chunk_overlap=chunk_overlap,
                strategy=request.chunk_strategy,
            )
            if input_text
            else DOCUMENTS
        )
        embedding_ms = await self._prepare_index_for_documents(embedding, vectorstore, documents)
        retrieval_start = time.perf_counter()
        context = {
            "documents": documents,
            "embedding": embedding,
            "vectorstore": vectorstore,
            "bm25_weight": request.options.get("bm25_weight", 0.4),
            "vector_weight": request.options.get("vector_weight", 0.6),
        }
        result = await pipeline.run(
            query=request.query,
            config={
                "top_k": request.top_k or settings.default_top_k,
                "retriever": retriever if request.retriever else VectorRetriever(),
                "n_context": request.n_context,
            },
            context=context,
        )
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

        generation_start = time.perf_counter()
        answer = result["answer"]
        generation_ms = (time.perf_counter() - generation_start) * 1000

        eval_metrics = await self.evaluator.evaluate(request.query, answer, result["retrieved_chunks"])
        total_ms = (time.perf_counter() - start_total) * 1000

        chunks = [
            RetrievedChunk(
                id=chunk["id"],
                text=chunk["text"],
                source=chunk.get("source", "unknown"),
                score=float(chunk.get("score", 0.0)),
                metadata={k: v for k, v in chunk.items() if k not in {"id", "text", "source", "score"}},
            )
            for chunk in result["retrieved_chunks"]
        ]

        result_debug = result.get("debug", {})
        result_debug.update(
            {
                "chunk_count": len(documents),
                "chunk_size": request.chunk_size,
                "chunk_strategy": request.chunk_strategy,
                "chunk_lengths": [len(doc["text"]) for doc in documents],
            }
        )

        return ExperimentResponse(
            run_id=str(uuid.uuid4()),
            query=request.query,
            pipeline=request.pipeline,
            embedding=request.embedding,
            vectorstore=request.vectorstore,
            answer=answer,
            retrieved_chunks=chunks,
            metrics={
                "context_relevance": eval_metrics["context_relevance"],
                "answer_faithfulness": eval_metrics["answer_faithfulness"],
                "token_usage": int(eval_metrics["token_usage"]),
                "embedding_ms": round(embedding_ms, 2),
                "retrieval_ms": round(retrieval_ms, 2),
                "generation_ms": round(generation_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            debug=result_debug,
        )

    async def run_batch(
        self,
        query: str,
        runs: list[ExperimentRequest],
        input_text: str | None = None,
        chunk_size: int | None = None,
        chunk_strategy: str | None = None,
        n_context: int | None = None,
    ) -> list[ExperimentResponse]:
        payloads = [
            run.model_copy(
                update={
                    "query": query,
                    "input_text": input_text or run.input_text,
                    "chunk_size": chunk_size or run.chunk_size,
                    "chunk_strategy": chunk_strategy or run.chunk_strategy,
                    "n_context": n_context or run.n_context,
                }
            )
            for run in runs
        ]
        return await asyncio.gather(*(self.run_experiment(item) for item in payloads))
