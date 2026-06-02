"""
Interface definitions for components of the RAG Pipeline.

This module defines the abstract base classes that all embedding models,
vector stores, retrievers, and RAG pipelines must implement.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseEmbedding(ABC):
    """
    Abstract base class for text embedding models.
    """
    name: str

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of strings into high-dimensional vector representations.

        Args:
            texts (list[str]): The list of input texts to embed.

        Returns:
            list[list[float]]: A list of embedding vectors corresponding to the input texts.
        """
        raise NotImplementedError


class BaseVectorStore(ABC):
    """
    Abstract base class for vector databases and storage adapters.
    """
    name: str

    @abstractmethod
    async def add(self, vectors: list[list[float]], metadata: list[dict[str, Any]]) -> None:
        """
        Store vectors along with their associated metadata in the store.

        Args:
            vectors (list[list[float]]): The list of vectors to store.
            metadata (list[dict[str, Any]]): The corresponding list of metadata dicts for the vectors.
        """
        raise NotImplementedError

    @abstractmethod
    async def search(self, query_vector: list[float], top_k: int) -> list[dict[str, Any]]:
        """
        Search for top_k closest vectors to the given query vector.

        Args:
            query_vector (list[float]): The vector representation of the query.
            top_k (int): The number of closest matches to retrieve.

        Returns:
            list[dict[str, Any]]: A list of metadata dicts representing the retrieved documents,
                                  each containing a 'score' attribute.
        """
        raise NotImplementedError


class BaseRetriever(ABC):
    """
    Abstract base class for document retrieval strategies.
    """
    name: str

    @abstractmethod
    async def retrieve(self, query: str, top_k: int, context: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Retrieve relevant chunks/documents for a query given a runtime context.

        Args:
            query (str): The search query.
            top_k (int): The number of documents to retrieve.
            context (dict[str, Any]): Dictionary containing resources like the active embedding module,
                                      vector store, and document corpus.

        Returns:
            list[dict[str, Any]]: A sorted list of retrieved chunks with relevance scores.
        """
        raise NotImplementedError


class BaseRAGPipeline(ABC):
    """
    Abstract base class for RAG pipelines that coordinate retrieval and LLM generation.
    """
    name: str

    @abstractmethod
    async def run(self, query: str, config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        """
        Run the complete RAG pipeline: retrieve context and generate an answer using the LLM.

        Args:
            query (str): The question asked by the user.
            config (dict[str, Any]): Configuration settings (e.g. top_k, n_context parameters).
            context (dict[str, Any]): Context resources for retrieval and embedding.

        Returns:
            dict[str, Any]: A dictionary containing:
                            - "answer": the LLM generated string response.
                            - "retrieved_chunks": the list of chunk dictionaries used.
                            - "debug": any diagnostic info.
        """
        raise NotImplementedError
