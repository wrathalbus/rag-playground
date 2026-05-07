from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import get_experiment_service
from app.core.schemas import BatchExperimentRequest, ExperimentRequest, ExperimentResponse
from app.services.experiment_service import ExperimentService


router = APIRouter()


@router.get("/pipelines")
async def get_pipelines(service: ExperimentService = Depends(get_experiment_service)) -> dict:
    return {"pipelines": service.deps.pipelines.list_names()}


@router.get("/embeddings")
async def get_embeddings(service: ExperimentService = Depends(get_experiment_service)) -> dict:
    return {"embeddings": service.deps.embeddings.list_names()}


@router.get("/vectorstores")
async def get_vectorstores(service: ExperimentService = Depends(get_experiment_service)) -> dict:
    return {"vectorstores": service.deps.vectorstores.list_names()}


@router.post("/run-experiment", response_model=ExperimentResponse)
async def run_experiment(
    request: ExperimentRequest, service: ExperimentService = Depends(get_experiment_service)
) -> ExperimentResponse:
    try:
        return await service.run_experiment(request)
    except KeyError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post("/run-experiments", response_model=list[ExperimentResponse])
async def run_experiments(
    request: BatchExperimentRequest, service: ExperimentService = Depends(get_experiment_service)
) -> list[ExperimentResponse]:
    if not request.runs:
        raise HTTPException(status_code=400, detail="runs cannot be empty")
    return await service.run_batch(
        query=request.query,
        input_text=request.input_text,
        chunk_size=request.chunk_size,
        chunk_strategy=request.chunk_strategy,
        n_context=request.n_context,
        runs=request.runs,
    )
