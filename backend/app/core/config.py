"""
Configuration settings for the RAG Playground application.

This module retrieves settings from environment variables and provides a
type-safe Settings dataclass.
"""
from dotenv import load_dotenv
import os
from dataclasses import dataclass

load_dotenv()

@dataclass(frozen=True)
class Settings:
    """
    Application settings loaded from environment variables with fallback defaults.

    Attributes:
        app_name (str): The display name of the application.
        app_env (str): The environment of the application (e.g., 'dev', 'prod').
        default_top_k (int): Default number of documents to retrieve.
        vector_dim (int): Dimensionality of the vectors used by embedding model and vector store.
        ollama_embedding_model (str): The name of the model to use for embeddings via Ollama.
        ollama_llm_model (str): The name of the LLM model to use for generation via Ollama.
    """
    app_name: str = os.getenv("RAG_APP_NAME", "RAG Playground")
    app_env: str = os.getenv("RAG_APP_ENV", "dev")
    default_top_k: int = int(os.getenv("RAG_DEFAULT_TOP_K", "5"))
    vector_dim: int = int(os.getenv("RAG_VECTOR_DIM", "64"))
    ollama_embedding_model: str = os.getenv("RAG_OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    ollama_llm_model: str = os.getenv("RAG_OLLAMA_LLM_MODEL", "glm-5:cloud")


settings = Settings()
