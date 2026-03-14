## Architecture Overview

The system implements a standard RAG pipeline: a user query is processed by the API,
retrieved against both keyword and vector indexes, optionally reranked, then passed
to the LLM for final answer generation with citations. Redis provides caching to
reduce duplicate work, and Prometheus/Grafana track system health and performance.

```mermaid
flowchart LR
  U[User / Client] --> API[FastAPI /query]
  API --> C[Redis Cache]
  API --> R[Hybrid Retriever]
  R --> BM25[BM25 Index]
  R --> VS[Weaviate Vector Store]
  R --> RR[Cross-Encoder Reranker]
  RR --> LLM[LLM Client]
  LLM --> API
  API --> U

  API --> M[Prometheus Metrics]
  M --> G[Grafana Dashboards]
```

## Technology Choices and Rationale

- FastAPI: async-first API with minimal overhead and easy OpenAPI docs.
- Weaviate: managed schema, scalable vector search, and hybrid-ready design.
- Redis: low-latency caching for embeddings and responses.
- SentenceTransformers: strong baseline embeddings, easy local inference.
- Cross-encoder reranker: improves top-k precision when needed.
- Prometheus/Grafana: standard metrics and visualization stack.

## Scalability Analysis

### 10K Documents
- Single Weaviate instance with a single collection is sufficient.
- Batch indexing and moderate chunk sizes (256-512 tokens) are adequate.
- Hybrid retrieval with light reranking is fast enough for interactive use.

### 1M Documents
- Use multiple Weaviate shards/replicas and dedicated storage volumes.
- Background indexing workers and offline embedding generation.
- Cache hot queries and embeddings in Redis.
- Consider separating ingestion and query services.

### 1000 QPS
- Scale API horizontally behind a load balancer.
- Use Redis for response caching and embedding cache.
- Limit reranking to top-10 candidates only or run it conditionally.
- Pre-warm Weaviate caches and use dedicated vector search nodes.

## Cost Projections (Rough Estimates)

Assumptions:
- Average input 600 tokens, output 200 tokens per query.
- Gemini pricing from the codebase estimates: $0.25 / 1M input tokens,
  $0.50 / 1M output tokens.
- 1 query per minute baseline for monthly estimate (43,200 queries/month).

Estimated LLM cost per query:
- Input: 600 * $0.25 / 1,000,000 = $0.00015
- Output: 200 * $0.50 / 1,000,000 = $0.00010
- Total: ~$0.00025 per query

Estimated monthly LLM cost (43,200 queries):
- ~$10.80/month

Infrastructure costs depend on hosting and Weaviate sizing:
- 10K docs: single instance, minimal cost.
- 1M docs: multi-node Weaviate + storage volumes.
- 1000 QPS: multiple API nodes + higher Redis/Weaviate capacity.
