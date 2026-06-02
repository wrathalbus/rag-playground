"""
Pydantic schemas and models for the API request/response validation.

Defines schemas for experiments, batch experiments, chunks, metrics, and responses.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ExperimentRequest(BaseModel):
    """
    Schema representing a single RAG experiment configuration request.
    """
    query: str = Field(description="The query or prompt text to run through the RAG pipeline.")
    input_text: str | None = Field(default=None, description="Optional custom document corpus to index and query against.")
    chunk_size: int = Field(default=80, ge=10, le=1000, description="Target character size for text chunks.")
    chunk_strategy: Literal["recursive_character", "strict_length"] = Field(
        default="recursive_character", description="Algorithm strategy used for segmenting text into chunks."
    )
    n_context: int = Field(default=3, ge=1, le=50, description="Number of context chunks to feed to the LLM.")
    pipeline: str = Field(default="simple_rag", description="Name of the registered RAG pipeline plugin.")
    embedding: str = Field(default="ollama", description="Name of the registered embedding model adapter.")
    vectorstore: str = Field(default="chroma", description="Name of the registered vector store adapter.")
    retriever: str | None = Field(default=None, description="Optional retriever name to override the default pipeline retriever.")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of candidate chunks retrieved from vector search.")
    options: dict = Field(default_factory=dict, description="Additional custom settings passed to retrieval/generation.")


class BatchExperimentRequest(BaseModel):
    """
    Schema for batch parallel experiments running several configurations side-by-side.
    """
    query: str = Field(description="The shared query or prompt text for all batch runs.")
    input_text: str | None = Field(default=None, description="Shared optional custom document corpus to index and query.")
    chunk_size: int = Field(default=80, ge=10, le=1000, description="Override target chunk size for all batch runs.")
    chunk_strategy: Literal["recursive_character", "strict_length"] = Field(
        default="recursive_character", description="Override chunking strategy for all batch runs."
    )
    n_context: int = Field(default=3, ge=1, le=50, description="Override number of context chunks for all batch runs.")
    runs: list[ExperimentRequest] = Field(default_factory=list, description="List of individual experiment requests to compare.")


class RetrievedChunk(BaseModel):
    """
    Data model representing a chunk retrieved from the vector store or index.
    """
    id: str = Field(description="Unique identifier for the document chunk.")
    text: str = Field(description="The raw text content of the chunk.")
    source: str = Field(description="The source document identifier.")
    score: float = Field(description="Retrieval similarity or relevance score.")
    metadata: dict = Field(default_factory=dict, description="Optional metadata key-value attributes.")


class ExperimentMetrics(BaseModel):
    """
    Data model representing performance and quality metrics computed for a run.
    """
    context_relevance: float = Field(description="Relevance score of retrieved chunks to the input query [0, 1].")
    answer_faithfulness: float = Field(description="Faithfulness score measuring how grounded the answer is in the chunks [0, 1].")
    token_usage: int = Field(description="Aggregated number of tokens used in LLM generation.")
    embedding_ms: float = Field(description="Time elapsed during text indexing and embedding in milliseconds.")
    retrieval_ms: float = Field(description="Time elapsed during document retrieval in milliseconds.")
    generation_ms: float = Field(description="Time elapsed during LLM generation in milliseconds.")
    total_ms: float = Field(description="Overall runtime of the experiment in milliseconds.")


class ExperimentResponse(BaseModel):
    """
    Response schema returning comprehensive results and metrics of an experiment run.
    """
    run_id: str = Field(description="Universally unique identifier for this experiment run.")
    query: str = Field(description="The query sent to the RAG pipeline.")
    pipeline: str = Field(description="The pipeline model plugin used.")
    embedding: str = Field(description="The embedding adapter used.")
    vectorstore: str = Field(description="The vector store adapter used.")
    answer: str = Field(description="The final LLM generated text answer.")
    retrieved_chunks: list[RetrievedChunk] = Field(description="The full list of candidate chunks retrieved.")
    metrics: ExperimentMetrics = Field(description="Computed latency and evaluation metrics.")
    debug: dict = Field(default_factory=dict, description="Additional debug metrics or internal states.")
