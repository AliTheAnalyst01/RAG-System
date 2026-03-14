# RAG Evaluation Report

- Run ID: `20260114_202748`
- Timestamp: `2026-01-14T20:27:48.763737`

## Summary
- Total queries: 15
- Throughput (QPS): 235.142
- Avg latency (s): 0.004
- p50: 0.004s
- p95: 0.008s
- p99: 0.010s

## Retrieval Metrics
- precision@5: 0.267
- recall@5: 1.333
- ndcg@5: 1.152
- precision@10: 0.140
- recall@10: 1.400
- ndcg@10: 1.174
- mrr: 0.967

## Answer Quality Metrics

## Hallucination Metrics
- missing_sources: 0.000
- missing_citations: 0.000
- low_support_overlap: 0.000
- potential_hallucination: 0.000

## Cost Metrics
- Average cost/query: $0.000000
- Projected monthly cost: $0.00

## Profiling
- Profile output: `/home/faizan/Development/Rag_system_task/data/evaluation/profile_20260114_202748.txt`
-        15    0.000    0.000    0.004    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/redis/client.py:656(execute_command)
-        15    0.000    0.000    0.004    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/redis/client.py:659(_execute_command)
-        15    0.000    0.000    0.004    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/weaviate/collections/grpc/query.py:248(near_vector)
-       195    0.000    0.000    0.004    0.000 /usr/lib/python3.13/json/decoder.py:340(decode)
-       180    0.001    0.000    0.004    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/weaviate/collections/queries/base_executor.py:306(__parse_nonref_properties_result)
-        15    0.003    0.000    0.003    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/rank_bm25.py:107(get_scores)
-       195    0.003    0.000    0.003    0.000 /usr/lib/python3.13/json/decoder.py:351(raw_decode)
-        75    0.000    0.000    0.003    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/weaviate/validator.py:22(_validate_input)
