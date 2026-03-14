# RAG Evaluation Report

- Run ID: `20260114_211510`
- Timestamp: `2026-01-14T21:15:10.526796`

## Summary
- Total queries: 13
- Throughput (QPS): 220.648
- Avg latency (s): 0.004
- p50: 0.005s
- p95: 0.008s
- p99: 0.010s

## Retrieval Metrics
- precision@5: 0.795
- recall@5: 0.981
- ndcg@5: 0.981
- precision@10: 0.795
- recall@10: 0.981
- ndcg@10: 0.981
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
- Profile output: `/home/faizan/Development/Rag_system_task/data/evaluation/profile_20260114_211510.txt`
-        13    0.000    0.000    0.005    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/redis/client.py:659(_execute_command)
-        91    0.000    0.000    0.004    0.000 /usr/lib/python3.13/json/__init__.py:299(loads)
-        78    0.001    0.000    0.004    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/weaviate/collections/queries/base_executor.py:361(__result_to_generative_object)
-        91    0.000    0.000    0.004    0.000 /usr/lib/python3.13/json/decoder.py:340(decode)
-        65    0.000    0.000    0.004    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/weaviate/validator.py:22(_validate_input)
-       247    0.000    0.000    0.004    0.000 {built-in method builtins.any}
-        13    0.002    0.000    0.003    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/rank_bm25.py:107(get_scores)
-        91    0.003    0.000    0.003    0.000 /usr/lib/python3.13/json/decoder.py:351(raw_decode)
