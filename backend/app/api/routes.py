"""
API route definitions for the RAG Playground backend.

Exposes endpoints to list registered modules and execute single or batch experiments.
"""
import logging
from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import get_experiment_service
from app.core.schemas import BatchExperimentRequest, ExperimentRequest, ExperimentResponse
from app.services.experiment_service import ExperimentService

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/pipelines")
async def get_pipelines(service: ExperimentService = Depends(get_experiment_service)) -> dict:
    """
    List all registered RAG pipeline plugin names.
    """
    logger.debug("GET /pipelines requested")
    names = service.deps.pipelines.list_names()
    return {"pipelines": names}


@router.get("/embeddings")
async def get_embeddings(service: ExperimentService = Depends(get_experiment_service)) -> dict:
    """
    List all registered embedding model adapter names.
    """
    logger.debug("GET /embeddings requested")
    names = service.deps.embeddings.list_names()
    return {"embeddings": names}


@router.get("/vectorstores")
async def get_vectorstores(service: ExperimentService = Depends(get_experiment_service)) -> dict:
    """
    List all registered vector store adapter names.
    """
    logger.debug("GET /vectorstores requested")
    names = service.deps.vectorstores.list_names()
    return {"vectorstores": names}


@router.post("/run-experiment", response_model=ExperimentResponse)
async def run_experiment(
    request: ExperimentRequest, service: ExperimentService = Depends(get_experiment_service)
) -> ExperimentResponse:
    """
    Execute a single RAG experiment with specific pipeline, embedding, and vector store config.
    """
    logger.info(
        "POST /run-experiment: pipeline=%s, embedding=%s, vectorstore=%s, query='%s'",
        request.pipeline,
        request.embedding,
        request.vectorstore,
        request.query,
    )
    try:
        response = await service.run_experiment(request)
        logger.info("Experiment run %s completed successfully in %s ms", response.run_id, response.metrics.total_ms)
        return response
    except KeyError as error:
        logger.exception("KeyError during experiment execution: %s", error)
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        logger.exception("Unexpected error during experiment execution: %s", error)
        raise HTTPException(status_code=500, detail="Internal server error executing experiment.") from error


@router.post("/run-experiments", response_model=list[ExperimentResponse])
async def run_experiments(
    request: BatchExperimentRequest, service: ExperimentService = Depends(get_experiment_service)
) -> list[ExperimentResponse]:
    """
    Execute a batch of experiments side-by-side with a shared query.
    """
    logger.info("POST /run-experiments: query='%s', run_count=%d", request.query, len(request.runs))
    if not request.runs:
        logger.warning("POST /run-experiments failed validation: runs cannot be empty")
        raise HTTPException(status_code=400, detail="runs cannot be empty")
    try:
        responses = await service.run_batch(
            query=request.query,
            input_text=request.input_text,
            chunk_size=request.chunk_size,
            chunk_strategy=request.chunk_strategy,
            n_context=request.n_context,
            runs=request.runs,
        )
        logger.info("Batch run of %d experiments completed successfully", len(responses))
        return responses
    except Exception as error:
        logger.exception("Unexpected error during batch experiment execution: %s", error)
        raise HTTPException(status_code=500, detail="Internal server error executing batch experiments.") from error
