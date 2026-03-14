## Evaluation Report

Baseline Run ID: `20260114_203100`  
Baseline Timestamp: `2026-01-14T20:31:00.470684`

Optimized Run ID: `20260114_211533`  
Optimized Timestamp: `2026-01-14T21:15:33`

### Retrieval Metrics (Aligned Synthetic Test Set)

Baseline:

- `precision@5`: **0.4154**
- `recall@5`: **1.0**
- `ndcg@5`: **0.9798**
- `precision@10`: **0.2740**
- `recall@10`: **1.0**
- `ndcg@10`: **0.9798**
- `MRR`: **1.0**

Optimized (retrieval_top_k=2):

- `precision@5`: **0.8846**
- `recall@5`: **0.8462**
- `MRR`: **1.0**

Comparison notes:

- Precision@5 improved **+0.4692** after reducing retrieval depth.
- Recall dropped **-0.1538**, trade-off accepted for precision target.

### Latency Analysis

Baseline:

- Average latency: **0.00317s**
- p50: **0.00268s**
- p95: **0.00611s**
- p99: **0.00751s**
- Throughput: **~303 QPS** (synthetic run)

Optimized (retrieval_top_k=2):

- p95: **0.00769s**

Charts (generated):

- Baseline: `data/evaluation/latency_distribution_20260114_203100.png`
- Baseline: `data/evaluation/precision_recall_20260114_203100.png`
- Optimized: `data/evaluation/latency_distribution_20260114_211533.png`
- Optimized: `data/evaluation/precision_recall_20260114_211533.png`

### Hallucination Rate (Synthetic Retrieval‑Only Run)

This run used retrieval-only evaluation (generation disabled):

- Missing sources: **0.0**
- Missing citations: **0.0**
- Low support overlap: **0.0**
- Potential hallucination: **0.0**

Note: These values are zero because answer generation was disabled.

### Bottleneck Analysis (Profiling)

Top contributors from profile:

- Redis `get` and JSON decoding (cache lookups)
- Weaviate query result parsing
- BM25 scoring

Profile output:

- Baseline: `data/evaluation/profile_20260114_203100.txt`
- Optimized: `data/evaluation/profile_20260114_211533.txt`

### Optimization Recommendations and Changes

Changes applied:

1. **Retrieval depth tuned** (`retrieval_top_k=2`)

   - Precision@5 improved to **0.8846**
   - Recall trade-off to **0.8462**

2. **Connection pooling**

   - Redis: `REDIS_MAX_CONNECTIONS`
   - Weaviate: `WEAVIATE_POOL_*` via client connection config

3. **Smarter caching**

   - Embedding cache TTL: `EMBEDDING_CACHE_TTL_SECONDS`
   - Rerank cache TTL: `RERANK_CACHE_TTL_SECONDS`

4. **Request coalescing**
   - De-duplicates in-flight queries in the API.

### Cost Analysis and Projections

This run did not include LLM generation:

- Average cost/query: **$0.00**
- Projected monthly cost: **$0.00** (synthetic retrieval run)

For real LLM usage, see `ARCHITECTURE.md` for cost estimates based on token usage.
