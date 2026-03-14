# RAG Evaluation Report

- Run ID: `20260114_203100`
- Timestamp: `2026-01-14T20:31:00.470684`

## Summary
- Total queries: 13
- Throughput (QPS): 303.186
- Avg latency (s): 0.003
- p50: 0.003s
- p95: 0.006s
- p99: 0.008s

## Retrieval Metrics
- precision@5: 0.415
- recall@5: 1.000
- ndcg@5: 0.980
- precision@10: 0.274
- recall@10: 1.000
- ndcg@10: 0.980
- mrr: 1.000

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
- Profile output: `/home/faizan/Development/Rag_system_task/data/evaluation/profile_20260114_203100.txt`
-        13    0.000    0.000    0.003    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/redis/commands/core.py:1917(get)
-       195    0.000    0.000    0.003    0.000 /usr/lib/python3.13/json/decoder.py:340(decode)
-        13    0.000    0.000    0.003    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/redis/client.py:656(execute_command)
-        13    0.000    0.000    0.003    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/redis/client.py:659(_execute_command)
-       182    0.001    0.000    0.003    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/weaviate/collections/queries/base_executor.py:306(__parse_nonref_properties_result)
-       195    0.002    0.000    0.002    0.000 /usr/lib/python3.13/json/decoder.py:351(raw_decode)
-        13    0.002    0.000    0.002    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/rank_bm25.py:107(get_scores)
-        65    0.000    0.000    0.002    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/weaviate/validator.py:22(_validate_input)
