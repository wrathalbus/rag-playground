from functools import lru_cache

from app.core.registry import PluginRegistry
from app.core.interfaces import BaseEmbedding, BaseRAGPipeline, BaseRetriever, BaseVectorStore
from app.embeddings.local_embedding import (
    HuggingFaceEmbeddingAdapter,
    LocalHashEmbedding,
    OllamaEmbeddingAdapter,
    OpenAIEmbeddingAdapter,
)
from app.pipelines.pipelines import (
    AgenticRAGPipeline,
    GraphRAGPipeline,
    HybridRAGPipeline,
    PageIndexingRAGPipeline,
    SimpleRAGPipeline,
)
from app.retrievers.retrievers import (
    BM25Retriever,
    GraphRetriever,
    HybridRetriever,
    PageIndexingRetriever,
    VectorRetriever,
)
from app.services.experiment_service import ExperimentDependencies, ExperimentService
from app.vectorstores.in_memory_store import (
    ChromaVectorStoreAdapter,
    FaissVectorStoreAdapter,
    PineconeVectorStoreAdapter,
    WeaviateVectorStoreAdapter,
)


@lru_cache(maxsize=1)
def get_experiment_service() -> ExperimentService:
    embeddings = PluginRegistry[BaseEmbedding]("embedding")
    for plugin in [LocalHashEmbedding(), OpenAIEmbeddingAdapter(), HuggingFaceEmbeddingAdapter(), OllamaEmbeddingAdapter()]:
        embeddings.register(plugin.name, plugin)

    vectorstores = PluginRegistry[BaseVectorStore]("vectorstore")
    for plugin in [
        FaissVectorStoreAdapter(),
        ChromaVectorStoreAdapter(),
        WeaviateVectorStoreAdapter(),
        PineconeVectorStoreAdapter(),
    ]:
        vectorstores.register(plugin.name, plugin)

    retrievers = PluginRegistry[BaseRetriever]("retriever")
    for plugin in [
        VectorRetriever(),
        BM25Retriever(),
        HybridRetriever(),
        GraphRetriever(),
        PageIndexingRetriever(),
    ]:
        retrievers.register(plugin.name, plugin)

    pipelines = PluginRegistry[BaseRAGPipeline]("pipeline")
    for plugin in [
        SimpleRAGPipeline(),
        HybridRAGPipeline(),
        GraphRAGPipeline(),
        AgenticRAGPipeline(),
        PageIndexingRAGPipeline(),
    ]:
        pipelines.register(plugin.name, plugin)

    return ExperimentService(
        ExperimentDependencies(
            embeddings=embeddings,
            vectorstores=vectorstores,
            retrievers=retrievers,
            pipelines=pipelines,
        )
    )
