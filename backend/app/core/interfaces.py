from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseEmbedding(ABC):
    name: str

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class BaseVectorStore(ABC):
    name: str

    @abstractmethod
    async def add(self, vectors: list[list[float]], metadata: list[dict[str, Any]]) -> None:
        raise NotImplementedError

    @abstractmethod
    async def search(self, query_vector: list[float], top_k: int) -> list[dict[str, Any]]:
        raise NotImplementedError


class BaseRetriever(ABC):
    name: str

    @abstractmethod
    async def retrieve(self, query: str, top_k: int, context: dict[str, Any]) -> list[dict[str, Any]]:
        raise NotImplementedError


class BaseRAGPipeline(ABC):
    name: str

    @abstractmethod
    async def run(self, query: str, config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError
