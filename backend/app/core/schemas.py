from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ExperimentRequest(BaseModel):
    query: str
    input_text: str | None = None
    chunk_size: int = Field(default=80, ge=10, le=1000)
    chunk_strategy: Literal["recursive_character", "strict_length"] = "recursive_character"
    n_context: int = Field(default=3, ge=1, le=50)
    pipeline: str = "simple_rag"
    embedding: str = "ollama"
    vectorstore: str = "chroma"
    retriever: str | None = None
    top_k: int = Field(default=5, ge=1, le=50)
    options: dict = Field(default_factory=dict)


class BatchExperimentRequest(BaseModel):
    query: str
    input_text: str | None = None
    chunk_size: int = Field(default=80, ge=10, le=1000)
    chunk_strategy: Literal["recursive_character", "strict_length"] = "recursive_character"
    n_context: int = Field(default=3, ge=1, le=50)
    runs: list[ExperimentRequest] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    id: str
    text: str
    source: str
    score: float
    metadata: dict = Field(default_factory=dict)


class ExperimentMetrics(BaseModel):
    context_relevance: float
    answer_faithfulness: float
    token_usage: int
    embedding_ms: float
    retrieval_ms: float
    generation_ms: float
    total_ms: float


class ExperimentResponse(BaseModel):
    run_id: str
    query: str
    pipeline: str
    embedding: str
    vectorstore: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    metrics: ExperimentMetrics
    debug: dict = Field(default_factory=dict)
