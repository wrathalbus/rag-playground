import { useEffect, useMemo, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";
const STORAGE_KEYS = {
  inputText: "rag_playground_input_text",
  query: "rag_playground_query"
};

async function fetchOptions(path, key) {
  const response = await fetch(`${API_BASE}${path}`);
  if (!response.ok) throw new Error(`Failed to fetch ${key}`);
  const data = await response.json();
  return data[key] || [];
}

const defaultRun = {
  pipeline: "simple_rag",
  embedding: "ollama",
  vectorstore: "chroma",
  top_k: 5
};

export default function App() {
  const [inputText, setInputText] = useState(() => {
    const saved = localStorage.getItem(STORAGE_KEYS.inputText);
    return (
      saved ||
      "Retrieval augmented generation combines retrieval with language generation to ground answers. Hybrid retrieval often blends sparse BM25 scores with dense vector similarity scores."
    );
  });
  const [chunkSize, setChunkSize] = useState(80);
  const [chunkStrategy, setChunkStrategy] = useState("recursive_character");
  const [nContext, setNContext] = useState(3);
  const [query, setQuery] = useState(() => {
    const saved = localStorage.getItem(STORAGE_KEYS.query);
    return saved || "How does hybrid retrieval improve RAG?";
  });
  const [pipelines, setPipelines] = useState([]);
  const [embeddings, setEmbeddings] = useState([]);
  const [vectorstores, setVectorstores] = useState([]);
  const [runs, setRuns] = useState([{ ...defaultRun }]);
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([
      fetchOptions("/pipelines", "pipelines"),
      fetchOptions("/embeddings", "embeddings"),
      fetchOptions("/vectorstores", "vectorstores")
    ])
      .then(([pipelineList, embeddingList, vectorstoreList]) => {
        setPipelines(pipelineList);
        setEmbeddings(embeddingList);
        setVectorstores(vectorstoreList);
      })
      .catch((err) => setError(err.message));
  }, []);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEYS.inputText, inputText);
  }, [inputText]);

  useEffect(() => {
    localStorage.setItem(STORAGE_KEYS.query, query);
  }, [query]);

  const canRun = useMemo(
    () => inputText.trim().length > 0 && query.trim().length > 0 && chunkSize >= 10 && nContext >= 1 && runs.length > 0,
    [inputText, query, chunkSize, nContext, runs]
  );

  const updateRun = (index, key, value) => {
    setRuns((current) =>
      current.map((run, idx) => (idx === index ? { ...run, [key]: key === "top_k" ? Number(value) : value } : run))
    );
  };

  const addRun = () => setRuns((current) => [...current, { ...defaultRun }]);
  const removeRun = (index) => setRuns((current) => current.filter((_, idx) => idx !== index));

  const execute = async () => {
    setLoading(true);
    setError("");
    try {
      const normalizedInputText = inputText.trim();
      const normalizedQuery = query.trim();
      const normalizedChunkSize = Number(chunkSize);
      const normalizedNContext = Number(nContext);
      const runsWithQuery = runs.map((run) => ({
        ...run,
        query: normalizedQuery,
        input_text: normalizedInputText,
        chunk_size: normalizedChunkSize,
        chunk_strategy: chunkStrategy
      }));
      const response = await fetch(`${API_BASE}/run-experiments`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: normalizedQuery,
          input_text: normalizedInputText,
          chunk_size: normalizedChunkSize,
          chunk_strategy: chunkStrategy,
          n_context: normalizedNContext,
          runs: runsWithQuery
        })
      });
      if (!response.ok) {
        throw new Error(await response.text());
      }
      const data = await response.json();
      setResults(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <header className="page-header">
        <h1>RAG Playground</h1>
        <p>Chunk text, run similarity search, and compare retrieval strategies.</p>
      </header>
      <div className="card">
        <h2>Config Panel</h2>
        <label className="field-label">Input Text</label>
        <textarea
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
          rows={6}
          placeholder="Paste source text here. It will be chunked, embedded, and searched using your query."
        />
        <div className="config-row">
          <div>
            <label className="field-label">Chunk Size (characters)</label>
            <input
              type="number"
              min="10"
              max="1000"
              value={chunkSize}
              onChange={(e) => setChunkSize(Number(e.target.value))}
              placeholder="Chunk size (characters)"
            />
          </div>
          <div>
            <label className="field-label">Chunk Strategy</label>
            <select value={chunkStrategy} onChange={(e) => setChunkStrategy(e.target.value)}>
              <option value="recursive_character">RecursiveCharacterTextSplitter</option>
              <option value="strict_length">Strict length splitting</option>
            </select>
          </div>
        </div>
        <div className="config-row">
          <div>
            <label className="field-label">Context Chunks (N)</label>
            <input
              type="number"
              min="1"
              max="50"
              value={nContext}
              onChange={(e) => setNContext(Number(e.target.value))}
              placeholder="Top-N chunks sent to LLM"
            />
          </div>
          <div />
        </div>
        <label className="field-label">Query</label>
        <textarea value={query} onChange={(e) => setQuery(e.target.value)} rows={3} />
        {runs.map((run, index) => (
          <div className="run-row" key={`run-${index}`}>
            <select value={run.pipeline} onChange={(e) => updateRun(index, "pipeline", e.target.value)}>
              {pipelines.map((item) => (
                <option key={item} value={item}>
                  {item}
                </option>
              ))}
            </select>
            <select value={run.embedding} onChange={(e) => updateRun(index, "embedding", e.target.value)}>
              {embeddings.map((item) => (
                <option key={item} value={item}>
                  {item}
                </option>
              ))}
            </select>
            <select value={run.vectorstore} onChange={(e) => updateRun(index, "vectorstore", e.target.value)}>
              {vectorstores.map((item) => (
                <option key={item} value={item}>
                  {item}
                </option>
              ))}
            </select>
            <input
              type="number"
              min="1"
              max="20"
              value={run.top_k}
              onChange={(e) => updateRun(index, "top_k", e.target.value)}
            />
            {runs.length > 1 && (
              <button className="danger" onClick={() => removeRun(index)}>
                Remove
              </button>
            )}
          </div>
        ))}
        <div className="buttons">
          <button onClick={addRun}>Add Config</button>
          <button className="primary" onClick={execute} disabled={!canRun || loading}>
            {loading ? "Running..." : "Run Experiments"}
          </button>
        </div>
      </div>

      {error && <p className="error">{error}</p>}

      <div className="results-grid">
        {results.map((result) => {
          return (
            <div className="card" key={result.run_id}>
              <h3>
                {result.pipeline} | {result.embedding} | {result.vectorstore}
              </h3>
              <div className="answer-block">
                <h4>Answer</h4>
                <pre style={{ whiteSpace: "pre-wrap" }}>{result.answer}</pre>
              </div>
              <div className="grounded-context">
                <h4>Grounded Context</h4>
                <pre style={{ whiteSpace: "pre-wrap" }}>{result.debug?.grounded_context || ""}</pre>
              </div>
              <div className="meta-grid">
                <div>
                  <strong>Latency (ms):</strong> emb={result.metrics.embedding_ms}, ret={result.metrics.retrieval_ms},
                  gen={result.metrics.generation_ms}, total={result.metrics.total_ms}
                </div>
                <div>
                  <strong>Metrics:</strong> relevance={result.metrics.context_relevance}, faithfulness=
                  {result.metrics.answer_faithfulness}, tokens={result.metrics.token_usage}
                </div>
                <div>
                  <strong>Chunking:</strong> count={result.debug?.chunk_count ?? 0}, size=
                  {result.debug?.chunk_size ?? "n/a"}, strategy={result.debug?.chunk_strategy ?? "n/a"}
                </div>
              </div>
              <h4>Retrieved Chunks</h4>
              <ul className="chunk-list">
                {result.retrieved_chunks.map((chunk, index) => (
                  <li key={chunk.id}>
                    <div className="chunk-top">
                      <span className="rank-badge">#{index + 1}</span>
                      <strong>{chunk.id}</strong>
                      <span className="source-pill">{chunk.source}</span>
                      <span className="score-pill">score {chunk.score.toFixed(3)}</span>
                    </div>
                    <pre>{chunk.text}</pre>
                  </li>
                ))}
              </ul>
            </div>
          );
        })}
      </div>
    </div>
  );
}
