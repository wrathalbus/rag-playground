"""
Main entrypoint for the RAG Playground FastAPI backend.

This module initializes the FastAPI application, configures CORS middleware,
registers the API routes, and configures the global logging settings.
"""
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings

# Configure global logging
logging.basicConfig(
    level=logging.INFO if settings.app_env != "dev" else logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

logger.info("Initializing FastAPI application: %s in %s environment", settings.app_name, settings.app_env)

app = FastAPI(
    title=settings.app_name,
    description="Backend API for comparing different RAG pipelines and configurations.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/health")
async def health() -> dict:
    """
    Health check endpoint to verify that the API server is running.

    Returns:
        dict: A dictionary indicating status is ok.
    """
    logger.debug("Health check requested")
    return {"status": "ok"}
