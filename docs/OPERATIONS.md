## Operations Guide (Runbook)

### Monitoring Setup

1. Start services:
   ```bash
   docker compose up -d
   ```
2. Confirm Prometheus is running:
   - `http://localhost:9090`
3. Confirm Grafana is running:
   - `http://localhost:3001` (admin/admin by default in compose)
4. Verify metrics endpoint:
   ```bash
   curl -s http://localhost:8000/metrics | head -20
   ```

Key metrics exposed:
- `rag_query_latency_seconds` (p50/p95/p99)
- `rag_errors_total`
- `rag_total_queries`
- `rag_retrieval_latency_seconds`
- `rag_llm_latency_seconds`
- `rag_cost_per_query_usd`

### Alert Configuration and Thresholds

Recommended alerts (Prometheus):

- **High p95 latency**: p95 > 3s for 5 minutes
- **Error rate**: > 1% 5xx in 5 minutes
- **Weaviate unavailable**: health endpoint reports `vector_store=error`
- **Redis unavailable**: health endpoint reports `redis=error`
- **LLM failure spike**: `rag_llm_calls{status="error"}` > 5/min

Example Prometheus rule (p95):
```yaml
- alert: HighLatencyP95
  expr: histogram_quantile(0.95, sum by (le) (rate(rag_query_latency_seconds_bucket[5m]))) > 3
  for: 5m
  labels:
    severity: warning
  annotations:
    summary: "p95 latency > 3s"
```

### Troubleshooting Guide

**API returns 500 errors**
- Check `docker compose logs rag-api --tail 200`
- Verify `GEMINI_API_KEY` is set if generation is enabled.
- Confirm Weaviate and Redis are reachable.

**Weaviate is down**
- Check `docker compose ps` and logs for `rag-weaviate`.
- Restart: `docker compose restart weaviate`
- Confirm readiness: `curl -s http://localhost:8080/v1/.well-known/ready`

**Redis cache errors**
- Check `docker compose logs rag-redis --tail 200`
- Restart Redis: `docker compose restart redis`
- API continues without cache if Redis is down.

**High latency**
- Check `rag_query_latency_seconds` and `rag_llm_latency_seconds`.
- Disable reranking or reduce `top_k`.
- Scale API horizontally if needed.

### Reindexing Procedures

Current API `/reindex` is a placeholder. For manual reindex:

1. Collect/load documents (custom pipeline).
2. Chunk documents (`FixedSizeChunker` or `SemanticChunker`).
3. Build BM25 index and vector index.
4. Rebuild Weaviate collection if schema changed.

Example (synthetic evaluation):
```bash
uv run python scripts/verify_test_alignment.py
```

### Backup and Recovery

**Weaviate**
- Data is stored in `weaviate_data` volume.
- Backup by snapshotting the Docker volume or exporting via Weaviate.
- Recovery: restore volume, then restart `rag-weaviate`.

**Redis**
- Data stored in `redis_data` volume with AOF enabled.
- Backup by snapshotting the volume.
- Recovery: restore volume, restart `rag-redis`.

### SLA Definitions

- **Uptime:** 99% monthly uptime.
- **Latency:** p95 < 3 seconds for `/query`.
- **Error rate:** < 1% 5xx errors.
- **Recovery:** < 15 minutes for single-component failures.
