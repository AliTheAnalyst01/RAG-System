# RAG Evaluation Report

- Run ID: `20260114_211533`
- Timestamp: `2026-01-14T21:15:33.747564`

## Summary
- Total queries: 13
- Throughput (QPS): 346.738
- Avg latency (s): 0.003
- p50: 0.002s
- p95: 0.008s
- p99: 0.010s

## Retrieval Metrics
- precision@5: 0.885
- recall@5: 0.846
- ndcg@5: 0.888
- precision@10: 0.885
- recall@10: 0.846
- ndcg@10: 0.888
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
- Profile output: `/home/faizan/Development/Rag_system_task/data/evaluation/profile_20260114_211533.txt`
-        13    0.002    0.000    0.002    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/rank_bm25.py:107(get_scores)
-        13    0.000    0.000    0.002    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/weaviate/collections/queries/base_executor.py:485(_result_to_generative_return)
-        13    0.000    0.000    0.002    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/weaviate/collections/queries/base_executor.py:467(_result_to_generative_query_return)
-        65    0.000    0.000    0.002    0.000 /usr/lib/python3.13/json/decoder.py:340(decode)
-        65    0.000    0.000    0.002    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/weaviate/validator.py:22(_validate_input)
-       247    0.000    0.000    0.002    0.000 {built-in method builtins.any}
-        13    0.000    0.000    0.002    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/weaviate/collections/collections/base.py:27(get)
-        13    0.000    0.000    0.002    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/weaviate/collections/collections/executor.py:65(_use)
