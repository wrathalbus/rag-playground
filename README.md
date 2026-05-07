# RAG Playground - Configurable LLM Retrieval Framework

Production-oriented playground for experimenting with interchangeable RAG strategies, retrieval components, and evaluation metrics.

## What is implemented

- FastAPI backend with plugin registries for:
  - embeddings
  - vector stores
  - retrievers
  - pipelines
- Pipelines:
  - `simple_rag`
  - `hybrid_rag`
  - `graph_rag`
  - `agentic_rag`
  - `page_indexing_rag`
- Experiment engine:
  - single run (`/run-experiment`)
  - parallel multi-run (`/run-experiments`)
- Evaluation/debug:
  - retrieved chunks
  - similarity scores
  - latency breakdown (embedding/retrieval/generation/total)
  - context relevance, answer faithfulness, token usage
- React frontend:
  - config panel (pipeline/embedding/vectorstore/top_k)
  - multi-run side-by-side comparison
  - debug output with chunks, scores, latency, metrics

## Architecture

Backend folders follow clean architecture boundaries:

- `backend/app/core`: settings, interfaces, registries, schemas
- `backend/app/pipelines`: RAG pipeline implementations
- `backend/app/retrievers`: retrieval algorithms
- `backend/app/embeddings`: embedding adapters
- `backend/app/vectorstores`: vector DB adapters
- `backend/app/evaluators`: metrics and analysis
- `backend/app/agents`: agentic query decomposition
- `backend/app/services`: orchestration/experiment service
- `backend/app/api`: FastAPI routes and DI container
- `backend/app/data`: sample corpus

### Pluggability model

Each component is a replaceable plugin registered by name at startup:

- `BaseEmbedding.embed(texts)`
- `BaseVectorStore.add(vectors, metadata)` / `search(query_vector, top_k)`
- `BaseRetriever.retrieve(query, top_k, context)`
- `BaseRAGPipeline.run(query, config, context)`

To add a new custom RAG strategy:

1. implement `BaseRAGPipeline`
2. register it in `api/deps.py`
3. it becomes discoverable through `/pipelines` automatically

No route changes required.

## API

- `GET /pipelines`
- `GET /embeddings`
- `GET /vectorstores`
- `POST /run-experiment`
- `POST /run-experiments` (batch parallel comparison)

Example:

```json
{
  "query": "How does hybrid retrieval improve RAG?",
  "pipeline": "hybrid_rag",
  "embedding": "openai",
  "vectorstore": "faiss",
  "top_k": 5
}
```

## Run locally

### Backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## Design decisions

- In-memory adapter implementations are used to keep runtime lightweight while preserving production-aligned interfaces (`faiss/chroma/weaviate/pinecone` adapter names).
- Experiment orchestration is centralized in `ExperimentService` to keep APIs thin and enforce dependency inversion.
- Embedding caching + async batch endpoint provide baseline performance controls.
- Agentic pipeline composes query decomposition with hybrid retrieval to demonstrate multi-step RAG behavior.

## Next production upgrades

- replace in-memory vector adapters with real SDK-backed stores (FAISS/Chroma/Weaviate/Pinecone)
- integrate real embedding providers (OpenAI/Hugging Face/local sentence-transformers)
- add LLM generation provider abstraction
- persist experiment runs and metrics
- add Redis/Celery workers for async job queue execution
