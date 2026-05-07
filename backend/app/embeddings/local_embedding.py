from __future__ import annotations

import hashlib
import urllib.error
import urllib.request
import json

from app.core.config import settings
from app.core.interfaces import BaseEmbedding


class LocalHashEmbedding(BaseEmbedding):
    name = "local"

    async def embed(self, texts: list[str]) -> list[list[float]]:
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
    name = "openai"


class HuggingFaceEmbeddingAdapter(LocalHashEmbedding):
    name = "huggingface"


class OllamaEmbeddingAdapter(LocalHashEmbedding):
    name = "ollama"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        model = settings.ollama_embedding_model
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
                with urllib.request.urlopen(request, timeout=8) as response:
                    data = json.loads(response.read().decode("utf-8"))
                    embedding = data.get("embedding")
                    if embedding and isinstance(embedding, list):
                        if len(embedding) >= settings.vector_dim:
                            vectors.append([float(v) for v in embedding[: settings.vector_dim]])
                        else:
                            padded = [float(v) for v in embedding] + [0.0] * (
                                settings.vector_dim - len(embedding)
                            )
                            vectors.append(padded)
                        continue
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                pass

            # Fallback keeps experiments runnable if Ollama is unavailable.
            vectors.extend(await super().embed([text]))
        return vectors
