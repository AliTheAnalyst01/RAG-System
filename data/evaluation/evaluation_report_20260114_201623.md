# RAG Evaluation Report

- Run ID: `20260114_201623`
- Timestamp: `2026-01-14T20:16:23.653286`

## Summary
- Total queries: 30
- Throughput (QPS): 106.895
- Avg latency (s): 0.009
- p50: 0.007s
- p95: 0.008s
- p99: 0.061s

## Retrieval Metrics
- precision@5: 0.000
- recall@5: 0.000
- ndcg@5: 0.000
- precision@10: 0.000
- recall@10: 0.000
- ndcg@10: 0.000
- mrr: 0.000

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
- Profile output: `/home/faizan/Development/Rag_system_task/data/evaluation/profile_20260114_201623.txt`
-      1110    0.001    0.000    0.055    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/torch/nn/modules/linear.py:130(forward)
-      1110    0.054    0.000    0.054    0.000 {built-in method torch._C._nn.linear}
-       180    0.001    0.000    0.049    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/transformers/pytorch_utils.py:182(apply_chunking_to_forward)
-       180    0.000    0.000    0.042    0.000 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/transformers/models/bert/modeling_bert.py:595(feed_forward_chunk)
-        30    0.000    0.000    0.040    0.001 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/tenacity/__init__.py:330(wrapped_f)
-        30    0.000    0.000    0.040    0.001 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/torch/nn/modules/module.py:1244(to)
-   3720/30    0.014    0.000    0.040    0.001 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/torch/nn/modules/module.py:927(_apply)
-        30    0.000    0.000    0.040    0.001 /home/faizan/Development/Rag_system_task/.venv/lib/python3.13/site-packages/tenacity/__init__.py:467(__call__)
