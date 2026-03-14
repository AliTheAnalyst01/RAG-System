"""Re-ranking layer using cross-encoder models for improved retrieval quality."""

import hashlib
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

from redis import Redis
from sentence_transformers import CrossEncoder

from .models import Chunk, ScoredChunk

# Configure logger
logger = logging.getLogger(__name__)

# Cache key prefix
CACHE_KEY_PREFIX = "rerank:"


class CrossEncoderReranker:
    """
    Re-ranker using cross-encoder models for improved retrieval quality.

    Cross-encoders provide better accuracy than bi-encoders by jointly encoding
    query-document pairs, but are slower due to the need to encode each pair separately.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        redis_client: Optional[Redis] = None,
        batch_size: int = 32,
        use_cuda: Optional[bool] = None,
    ):
        """
        Initialize the cross-encoder reranker.

        Args:
            model_name: Name of the cross-encoder model
            redis_client: Redis client instance (optional, for caching)
            batch_size: Batch size for batch scoring
            use_cuda: Whether to use CUDA (None = auto-detect)
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self.logger = logging.getLogger(self.__class__.__name__)

        # Initialize Redis client if not provided
        if redis_client is None:
            redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
            try:
                max_connections = int(os.getenv("REDIS_MAX_CONNECTIONS", "50"))
                self.redis_client = Redis.from_url(
                    redis_url, decode_responses=False, max_connections=max_connections
                )
                # Test connection
                self.redis_client.ping()
                self.logger.info(f"Connected to Redis at {redis_url}")
            except Exception as e:
                self.logger.warning(f"Failed to connect to Redis: {e}. Caching disabled.")
                self.redis_client = None
        else:
            self.redis_client = redis_client

        # Initialize cross-encoder model
        try:
            # Auto-detect CUDA availability if not specified
            if use_cuda is None:
                try:
                    import torch

                    use_cuda = torch.cuda.is_available()
                    self.logger.info(f"CUDA available: {use_cuda}")
                except ImportError:
                    use_cuda = False
                    self.logger.info("PyTorch not available, using CPU")

            device = "cuda" if use_cuda else "cpu"
            self.model = CrossEncoder(model_name, device=device)
            self.logger.info(f"Loaded cross-encoder model '{model_name}' on {device}")

        except Exception as e:
            self.logger.error(f"Failed to load cross-encoder model '{model_name}': {e}")
            raise

        # Statistics tracking
        self.total_reranks = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.total_rerank_latency = 0.0
        self.batch_scores = 0
        self.cache_ttl_seconds = int(os.getenv("RERANK_CACHE_TTL_SECONDS", "0"))

    def _hash_query_chunk_pair(self, query: str, chunk_content: str) -> str:
        """
        Generate a hash key for query-chunk pair.

        Args:
            query: Query string
            chunk_content: Chunk content string

        Returns:
            SHA256 hash as hexadecimal string
        """
        combined = f"{query}|||{chunk_content}"
        return hashlib.sha256(combined.encode("utf-8")).hexdigest()

    def _get_cache_key(self, query: str, chunk_content: str) -> str:
        """
        Get Redis cache key for a query-chunk pair.

        Args:
            query: Query string
            chunk_content: Chunk content string

        Returns:
            Cache key string
        """
        pair_hash = self._hash_query_chunk_pair(query, chunk_content)
        return f"{CACHE_KEY_PREFIX}{pair_hash}"

    def _get_from_cache(self, query: str, chunk_content: str) -> Optional[float]:
        """
        Retrieve reranking score from cache.

        Args:
            query: Query string
            chunk_content: Chunk content string

        Returns:
            Cached score or None if not in cache
        """
        if not self.redis_client:
            return None

        try:
            cache_key = self._get_cache_key(query, chunk_content)
            cached_data = self.redis_client.get(cache_key)

            if cached_data:
                score = float(cached_data.decode("utf-8"))
                self.logger.debug(f"Cache hit for query-chunk pair")
                return score
            else:
                self.logger.debug(f"Cache miss for query-chunk pair")
                return None

        except Exception as e:
            self.logger.warning(f"Error retrieving from cache: {e}")
            return None

    def _save_to_cache(self, query: str, chunk_content: str, score: float) -> None:
        """
        Save reranking score to cache.

        Args:
            query: Query string
            chunk_content: Chunk content string
            score: Reranking score
        """
        if not self.redis_client:
            return

        try:
            cache_key = self._get_cache_key(query, chunk_content)
            if self.cache_ttl_seconds > 0:
                self.redis_client.setex(cache_key, self.cache_ttl_seconds, str(score))
            else:
                self.redis_client.set(cache_key, str(score))
            self.logger.debug(f"Cached reranking score")

        except Exception as e:
            self.logger.warning(f"Error saving to cache: {e}")

    def rerank(
        self, query: str, chunks: List[ScoredChunk], top_k: int = 5
    ) -> List[ScoredChunk]:
        """
        Re-rank chunks using cross-encoder model.

        Args:
            query: Query string
            chunks: List of ScoredChunk objects to re-rank
            top_k: Number of top results to return

        Returns:
            List of re-ranked ScoredChunk objects sorted by reranking score (descending)
        """
        if not chunks:
            self.logger.warning("No chunks to rerank")
            return []

        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        start_time = time.time()
        self.total_reranks += 1

        self.logger.info(f"Reranking {len(chunks)} chunks for query: '{query[:50]}...'")

        # Prepare query-chunk pairs
        query_chunk_pairs = [(query, chunk.chunk.content) for chunk in chunks]
        reranked_chunks = []

        # Check cache for each pair
        scores_to_compute = []
        indices_to_compute = []
        cached_scores = {}

        for i, (query_text, chunk_content) in enumerate(query_chunk_pairs):
            cached_score = self._get_from_cache(query_text, chunk_content)
            if cached_score is not None:
                self.cache_hits += 1
                cached_scores[i] = cached_score
            else:
                self.cache_misses += 1
                scores_to_compute.append((query_text, chunk_content))
                indices_to_compute.append(i)

        # Compute scores for uncached pairs in batches
        computed_scores = {}
        if scores_to_compute:
            try:
                # Process in batches
                for batch_start in range(0, len(scores_to_compute), self.batch_size):
                    batch_end = min(batch_start + self.batch_size, len(scores_to_compute))
                    batch_pairs = scores_to_compute[batch_start:batch_end]
                    batch_indices = indices_to_compute[batch_start:batch_end]

                    # Score batch
                    batch_scores = self.model.predict(batch_pairs)
                    self.batch_scores += len(batch_pairs)

                    # Store scores and cache them
                    for idx, score in zip(batch_indices, batch_scores):
                        computed_scores[idx] = float(score)
                        # Cache the score
                        query_text, chunk_content = query_chunk_pairs[idx]
                        self._save_to_cache(query_text, chunk_content, float(score))

                    self.logger.debug(
                        f"Computed reranking scores for batch {batch_start // self.batch_size + 1}"
                    )

            except Exception as e:
                self.logger.error(f"Error computing reranking scores: {e}", exc_info=True)
                raise

        # Combine cached and computed scores
        all_scores = {**cached_scores, **computed_scores}

        # Create reranked chunks with new scores
        for i, original_chunk in enumerate(chunks):
            rerank_score = all_scores.get(i, 0.0)

            # Create new ScoredChunk with reranking score
            reranked_chunk = ScoredChunk(
                chunk=original_chunk.chunk,
                score=rerank_score,
                bm25_score=original_chunk.bm25_score,
                vector_score=original_chunk.vector_score,
                rank=None,  # Will be set after sorting
            )
            reranked_chunks.append(reranked_chunk)

        # Sort by reranking score (descending) and take top_k
        reranked_chunks.sort(key=lambda x: x.score, reverse=True)
        top_results = reranked_chunks[:top_k]

        # Assign ranks
        for i, result in enumerate(top_results):
            result.rank = i + 1

        # Track latency
        rerank_latency = time.time() - start_time
        self.total_rerank_latency += rerank_latency

        self.logger.info(
            f"Reranked {len(chunks)} chunks in {rerank_latency:.4f}s, "
            f"returning top {len(top_results)} results "
            f"(cache hits: {len(cached_scores)}, misses: {len(computed_scores)})"
        )

        return top_results

    def get_metrics(self) -> Dict[str, Any]:
        """
        Get reranking metrics.

        Returns:
            Dictionary with reranking statistics
        """
        avg_latency = (
            self.total_rerank_latency / self.total_reranks if self.total_reranks > 0 else 0.0
        )
        cache_hit_rate = (
            self.cache_hits / (self.cache_hits + self.cache_misses)
            if (self.cache_hits + self.cache_misses) > 0
            else 0.0
        )

        return {
            "total_reranks": self.total_reranks,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": cache_hit_rate,
            "total_latency": self.total_rerank_latency,
            "avg_latency": avg_latency,
            "batch_scores": self.batch_scores,
            "model_name": self.model_name,
            "cache_enabled": self.redis_client is not None,
        }

    def reset_metrics(self) -> None:
        """Reset reranking metrics."""
        self.total_reranks = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.total_rerank_latency = 0.0
        self.batch_scores = 0
        self.logger.info("Reranking metrics reset")


def compare_reranking_results(
    original_results: List[ScoredChunk], reranked_results: List[ScoredChunk]
) -> Dict[str, Any]:
    """
    Compare original and reranked results to show impact of reranking.

    Args:
        original_results: Original retrieval results
        reranked_results: Reranked results

    Returns:
        Dictionary with comparison metrics
    """
    # Score distribution
    original_scores = [r.score for r in original_results]
    reranked_scores = [r.score for r in reranked_results]

    original_mean = sum(original_scores) / len(original_scores) if original_scores else 0.0
    reranked_mean = sum(reranked_scores) / len(reranked_scores) if reranked_scores else 0.0

    original_min = min(original_scores) if original_scores else 0.0
    original_max = max(original_scores) if original_scores else 0.0
    reranked_min = min(reranked_scores) if reranked_scores else 0.0
    reranked_max = max(reranked_scores) if reranked_scores else 0.0

    # Position changes
    original_chunk_ids = [r.chunk.chunk_id for r in original_results]
    position_changes = []

    for i, reranked_chunk in enumerate(reranked_results):
        chunk_id = reranked_chunk.chunk.chunk_id
        try:
            original_position = original_chunk_ids.index(chunk_id) + 1  # 1-indexed
            new_position = i + 1  # 1-indexed
            position_change = new_position - original_position
            position_changes.append(
                {
                    "chunk_id": chunk_id[:8],
                    "original_position": original_position,
                    "new_position": new_position,
                    "change": position_change,
                }
            )
        except ValueError:
            # Chunk not in original results (shouldn't happen)
            position_changes.append(
                {
                    "chunk_id": chunk_id[:8],
                    "original_position": None,
                    "new_position": i + 1,
                    "change": None,
                }
            )

    # Top-k overlap
    top_k = min(len(original_results), len(reranked_results))
    original_top_ids = set([r.chunk.chunk_id for r in original_results[:top_k]])
    reranked_top_ids = set([r.chunk.chunk_id for r in reranked_results[:top_k]])
    overlap = len(original_top_ids & reranked_top_ids)

    return {
        "original_results_count": len(original_results),
        "reranked_results_count": len(reranked_results),
        "score_distribution": {
            "original": {
                "mean": original_mean,
                "min": original_min,
                "max": original_max,
            },
            "reranked": {
                "mean": reranked_mean,
                "min": reranked_min,
                "max": reranked_max,
            },
        },
        "position_changes": position_changes,
        "top_k_overlap": {
            "k": top_k,
            "overlap": overlap,
            "overlap_rate": overlap / top_k if top_k > 0 else 0.0,
        },
    }
