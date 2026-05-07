import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("RAG_APP_NAME", "RAG Playground")
    app_env: str = os.getenv("RAG_APP_ENV", "dev")
    default_top_k: int = int(os.getenv("RAG_DEFAULT_TOP_K", "5"))
    vector_dim: int = int(os.getenv("RAG_VECTOR_DIM", "64"))
    ollama_embedding_model: str = os.getenv("RAG_OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    ollama_llm_model: str = os.getenv("RAG_OLLAMA_LLM_MODEL", "glm-5:cloud")


settings = Settings()
