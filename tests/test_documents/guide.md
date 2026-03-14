# Retrieval Guide

Hybrid retrieval combines keyword search (BM25) with vector similarity search.

Precision measures how many retrieved items are relevant.
Recall measures how many relevant items were retrieved.
Mean Reciprocal Rank (MRR) rewards systems that return a relevant result early.
NDCG weights relevant results higher at the top of the list.

Embeddings are dense vectors used for semantic similarity.
Vector search retrieves the closest embeddings for a query.

Caching can reduce latency by avoiding repeated work.
