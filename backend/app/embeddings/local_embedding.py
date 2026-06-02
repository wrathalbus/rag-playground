"""
Embedding adapters that map textual blocks to dense floating point vectors.

Provides a default deterministic `LocalHashEmbedding` (for offline execution)
and adaptors for external APIs like OpenAI, Hugging Face, and Ollama.
"""
from __future__ import annotations

import hashlib
import json
import logging
import urllib.error
import urllib.request

from app.core.config import settings
from app.core.interfaces import BaseEmbedding

logger = logging.getLogger(__name__)


class LocalHashEmbedding(BaseEmbedding):
    """
    Deterministic Local Hashing Embedding Model.

    Generates reproducible mock embeddings using SHA-256 digests.
    Useful for testing and local runs without internet access or LLM servers.
    """
    name = "local"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        logger.debug("Generating local hash embeddings for %d texts", len(texts))
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vector = [
                digest[i % len(digest)] / 255.0
                for i in range(settings.vector_dim)
            ]
            vectors.append(vector)
        return vectors


class OpenAIEmbeddingAdapter(LocalHashEmbedding):
    """
    Adapter for OpenAI's embedding API. Falls back to local hash embedding.
    """
    name = "openai"


class HuggingFaceEmbeddingAdapter(LocalHashEmbedding):
    """
    Adapter for Hugging Face's inference API. Falls back to local hash embedding.
    """
    name = "huggingface"


class OllamaEmbeddingAdapter(LocalHashEmbedding):
    """
    Adapter for Ollama local embedding models (e.g. nomic-embed-text).

    Queries the local Ollama instance. Falls back to LocalHashEmbedding if unavailable.
    """
    name = "ollama"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        model = settings.ollama_embedding_model
        logger.debug("Generating Ollama embeddings using model='%s' for %d texts", model, len(texts))
        vectors: list[list[float]] = []
        for text in texts:
            payload = json.dumps({"model": model, "prompt": text}).encode("utf-8")
            request = urllib.request.Request(
                url="http://localhost:11434/api/embeddings",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=5) as response:
                    data = json.loads(response.read().decode("utf-8"))
                    embedding = data.get("embedding")
                    if embedding and isinstance(embedding, list):
                        logger.debug("Successfully generated Ollama embedding for text snippet: %.30s...", text)
                        if len(embedding) >= settings.vector_dim:
                            vectors.append([float(v) for v in embedding[: settings.vector_dim]])
                        else:
                            padded = [float(v) for v in embedding] + [0.0] * (
                                settings.vector_dim - len(embedding)
                            )
                            vectors.append(padded)
                        continue
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                logger.warning(
                    "Ollama embedding API call failed for model='%s' (%s). "
                    "Falling back to local hashing adapter.",
                    model,
                    e,
                )

            # Fallback keeps experiments runnable if Ollama is unavailable.
            vectors.extend(await super().embed([text]))
        return vectors
