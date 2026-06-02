"""
Orchestration service to run RAG experiments.

Handles document chunking (recursive and strict length strategies), vector store
indexing, cached embedding generation, pipeline execution, and performance measurement.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

from app.core.config import settings
from app.core.interfaces import BaseEmbedding, BaseRAGPipeline, BaseRetriever, BaseVectorStore
from app.core.registry import PluginRegistry
from app.core.schemas import ExperimentRequest, ExperimentResponse, RetrievedChunk
from app.data.sample_corpus import DOCUMENTS
from app.evaluators.metrics import RAGEvaluator
from app.retrievers.retrievers import VectorRetriever

logger = logging.getLogger(__name__)


@dataclass
class ExperimentDependencies:
    """
    Data container for runtime RAG dependencies.
    """
    embeddings: PluginRegistry[BaseEmbedding]
    vectorstores: PluginRegistry[BaseVectorStore]
    retrievers: PluginRegistry[BaseRetriever]
    pipelines: PluginRegistry[BaseRAGPipeline]


class ExperimentService:
    """
    Service orchestrating RAG experiments and parallel batch evaluations.
    """

    def __init__(self, deps: ExperimentDependencies) -> None:
        """
        Initialize the ExperimentService.

        Args:
            deps (ExperimentDependencies): Plugins container (embeddings, vectorstores, etc.).
        """
        self.deps = deps
        self.evaluator = RAGEvaluator()
        self._embedding_cache: dict[tuple[str, str], list[float]] = {}
        logger.info("ExperimentService initialized with cached embeddings capability.")

    async def _prepare_index(self, embedding: BaseEmbedding, vectorstore: BaseVectorStore) -> float:
        """
        Prepare vector store index using the preloaded default corpus DOCUMENTS.

        Args:
            embedding (BaseEmbedding): Embedding generator.
            vectorstore (BaseVectorStore): Vector database adapter.

        Returns:
            float: Time taken in milliseconds.
        """
        logger.info("Preparing default index for embedding='%s', vectorstore='%s'", embedding.name, vectorstore.name)
        start = time.perf_counter()
        texts = [doc["text"] for doc in DOCUMENTS]
        vectors = []
        cache_hits = 0
        for text in texts:
            cache_key = (embedding.name, text)
            if cache_key not in self._embedding_cache:
                logger.debug("Embedding cache miss for text: %.30s...", text)
                self._embedding_cache[cache_key] = (await embedding.embed([text]))[0]
            else:
                cache_hits += 1
            vectors.append(self._embedding_cache[cache_key])
        
        logger.info("Generated embeddings: Cache hits = %d/%d", cache_hits, len(texts))
        if hasattr(vectorstore, "clear"):
            logger.debug("Clearing existing vectors from store: %s", vectorstore.name)
            await vectorstore.clear()
        
        await vectorstore.add(vectors=vectors, metadata=DOCUMENTS)
        elapsed = (time.perf_counter() - start) * 1000
        logger.info("Default indexing complete in %.2f ms", elapsed)
        return elapsed

    @staticmethod
    def _build_text_splitter(
        strategy: str, chunk_size: int, chunk_overlap: int
    ) -> CharacterTextSplitter | RecursiveCharacterTextSplitter:
        """
        Build a LangChain text splitter based on the requested strategy.

        Args:
            strategy (str): Either 'strict_length' or 'recursive_character'.
            chunk_size (int): Maximum number of characters per chunk.
            chunk_overlap (int): Number of overlapping characters between consecutive chunks.

        Returns:
            A LangChain text splitter instance.
        """
        if strategy == "strict_length":
            logger.debug("Building CharacterTextSplitter (strict length, size=%d)", chunk_size)
            return CharacterTextSplitter(
                separator="",
                chunk_size=chunk_size,
                chunk_overlap=0,
                strip_whitespace=True,
            )

        logger.debug(
            "Building RecursiveCharacterTextSplitter (size=%d, overlap=%d)",
            chunk_size,
            chunk_overlap,
        )
        return RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", ". ", " "],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            strip_whitespace=True,
        )

    def _chunk_input_text(
        self, text: str, chunk_size: int, chunk_overlap: int, strategy: str
    ) -> list[dict[str, Any]]:
        """
        Segment user input text into logical document dicts using LangChain text splitters.

        Args:
            text (str): The raw text provided by the user.
            chunk_size (int): Size of chunks in characters.
            chunk_overlap (int): Overlap character length.
            strategy (str): Chunking strategy name ('recursive_character' or 'strict_length').

        Returns:
            list[dict[str, Any]]: Document objects containing 'id', 'source', 'page', and 'text'.
        """
        logger.info("Chunking input text (length=%d) using strategy='%s'", len(text), strategy)
        if not text.strip():
            return []

        splitter = self._build_text_splitter(strategy, chunk_size, chunk_overlap)
        chunk_texts = splitter.split_text(text)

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
        logger.info("Segmented input text into %d chunks.", len(chunks))
        return chunks

    async def _prepare_index_for_documents(
        self, embedding: BaseEmbedding, vectorstore: BaseVectorStore, documents: list[dict[str, Any]]
    ) -> float:
        """
        Generate embeddings and populate index for a custom list of documents.

        Args:
            embedding (BaseEmbedding): Embedding model to call.
            vectorstore (BaseVectorStore): Vector database plugin.
            documents (list[dict[str, Any]]): Prepared list of document chunks.

        Returns:
            float: Embedding and indexing latency in milliseconds.
        """
        start = time.perf_counter()
        texts = [doc["text"] for doc in documents]
        logger.info("Indexing %d documents using embedding='%s' into vectorstore='%s'", len(documents), embedding.name, vectorstore.name)
        
        vectors = []
        cache_hits = 0
        for text in texts:
            cache_key = (embedding.name, text)
            if cache_key not in self._embedding_cache:
                self._embedding_cache[cache_key] = (await embedding.embed([text]))[0]
            else:
                cache_hits += 1
            vectors.append(self._embedding_cache[cache_key])
            
        logger.debug("Embeddings generated. Cache hits: %d/%d", cache_hits, len(texts))
        if hasattr(vectorstore, "clear"):
            await vectorstore.clear()
            
        await vectorstore.add(vectors=vectors, metadata=documents)
        elapsed = (time.perf_counter() - start) * 1000
        logger.info("Document indexing completed in %.2f ms", elapsed)
        return elapsed

    async def run_experiment(self, request: ExperimentRequest) -> ExperimentResponse:
        """
        Run a single RAG experiment.

        Prepares documents, chunks text, loads plugins, indexes vectors, executes
        retrieval + LLM generation, evaluates results, and gathers performance metrics.

        Args:
            request (ExperimentRequest): User request with config parameters.

        Returns:
            ExperimentResponse: Computed response with answers, retrieved chunks, and quality metrics.
        """
        start_total = time.perf_counter()
        
        # Load registered plugins
        embedding = self.deps.embeddings.get(request.embedding)
        vectorstore = self.deps.vectorstores.get(request.vectorstore)
        pipeline = self.deps.pipelines.get(request.pipeline)
        retriever_name = request.retriever or "vector"
        retriever = self.deps.retrievers.get(retriever_name)

        logger.info("Starting experiment. Pipeline: %s, Embedding: %s, VectorStore: %s", request.pipeline, request.embedding, request.vectorstore)

        # Chunk user input if provided, else fall back to the default system corpus.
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

        # Index the selected documents (runs embeddings, clears vectorstore, and uploads documents)
        embedding_ms = await self._prepare_index_for_documents(embedding, vectorstore, documents)
        
        # Execute retrieval and pipeline run
        retrieval_start = time.perf_counter()
        context = {
            "documents": documents,
            "embedding": embedding,
            "vectorstore": vectorstore,
            "bm25_weight": request.options.get("bm25_weight", 0.4),
            "vector_weight": request.options.get("vector_weight", 0.6),
        }
        
        logger.info("Running pipeline.run() for pipeline='%s'", pipeline.name)
        result = await pipeline.run(
            query=request.query,
            config={
                "top_k": request.top_k or settings.default_top_k,
                "retriever": retriever,
                "n_context": request.n_context,
            },
            context=context,
        )
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
        
        # Generation time tracking
        generation_start = time.perf_counter()
        answer = result["answer"]
        generation_ms = (time.perf_counter() - generation_start) * 1000

        # Calculate metrics using evaluator
        logger.info("Evaluating quality metrics for generated response...")
        eval_metrics = await self.evaluator.evaluate(request.query, answer, result["retrieved_chunks"])
        total_ms = (time.perf_counter() - start_total) * 1000

        # Convert raw dict chunks into Pydantic models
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

        # Gather debug settings to return to UI client
        result_debug = result.get("debug", {})
        result_debug.update(
            {
                "chunk_count": len(documents),
                "chunk_size": request.chunk_size,
                "chunk_strategy": request.chunk_strategy,
                "chunk_lengths": [len(doc["text"]) for doc in documents],
            }
        )

        logger.info("Experiment run finished. Total duration: %.2f ms", total_ms)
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
        """
        Execute a batch of experiments in parallel asynchronously.

        Args:
            query (str): The shared search query.
            runs (list[ExperimentRequest]): Configurations to run.
            input_text (str, optional): Overriding custom context text.
            chunk_size (int, optional): Overriding chunk size.
            chunk_strategy (str, optional): Overriding chunking strategy.
            n_context (int, optional): Overriding n_context.

        Returns:
            list[ExperimentResponse]: The gathered list of response results.
        """
        logger.info("Starting batch run of %d experiments in parallel...", len(runs))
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
        results = await asyncio.gather(*(self.run_experiment(item) for item in payloads))
        logger.info("Successfully finished parallel execution of batch experiments.")
        return list(results)
