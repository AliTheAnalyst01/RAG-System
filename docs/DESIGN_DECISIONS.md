## Design Decisions

### Why Weaviate vs Pinecone vs FAISS

- Weaviate:
  - Open-source, self-hostable, and supports hybrid workflows.
  - Built-in schema and metadata filters.
  - Easier local development with Docker.
- Pinecone:
  - Managed service with strong reliability but higher cost.
  - Less control over storage and networking in local setups.
- FAISS:
  - Excellent performance for in-memory search but requires custom infra.
  - No built-in persistence or metadata filtering out of the box.

Decision: Weaviate provides the best balance for local development, production
scalability, and operational control.

### Why Hybrid Retrieval vs Semantic-only

Semantic retrieval is strong for meaning-based queries but can miss exact
keyword matches, especially for code snippets, identifiers, and precise terms.
BM25 captures lexical matching, while vector search captures semantic meaning.

Decision: Hybrid retrieval improves coverage and robustness across query types.

### Trade-off Analysis: Quality vs Speed vs Cost

- Higher recall and precision:
  - Increase top-k retrieval and add reranking (higher latency/cost).
- Lower latency:
  - Reduce top-k and disable reranking (possible precision drop).
- Lower cost:
  - Cache responses and embeddings; limit LLM calls.

Decision: Keep reranking optional and configurable; default to hybrid retrieval
with a modest top-k for a balanced baseline.

### Failure Modes and Recovery Strategies

- Weaviate unavailable:
  - Return degraded responses or skip vector retrieval.
  - Restart Weaviate and rebuild index if needed.
- Redis unavailable:
  - Disable caching and continue without failures.
- LLM failures or rate limits:
  - Circuit breaker + retries; return safe fallback responses.
- Embedding model download failures:
  - Retry, clear cache, or pre-warm models at build time.
- High latency spikes:
  - Scale API horizontally and tighten reranking limits.

Decision: Prioritize graceful degradation and clear error signaling to keep the
API available under partial outages.


