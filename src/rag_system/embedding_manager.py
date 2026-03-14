"""Embedding manager with Redis caching for efficient embedding generation."""

import asyncio
import hashlib
import json
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from redis import Redis

# Configure logger
logger = logging.getLogger(__name__)

# Cache key prefix
CACHE_KEY_PREFIX = "embedding:"


class EmbeddingManager:
    """
    Manager for generating embeddings with Redis caching.

    Supports async embedding generation, batch processing, and caching
    to reduce redundant computation and costs.
    """

    def __init__(
        self,
        redis_client: Optional[Redis] = None,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 32,
        use_cuda: Optional[bool] = None,
    ):
        """
        Initialize the embedding manager.

        Args:
            redis_client: Redis client instance (optional)
            model_name: Name of the sentence-transformers model
            batch_size: Batch size for batch embedding generation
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

        # Initialize model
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
            self.model = SentenceTransformer(model_name, device=device)
            self.logger.info(f"Loaded model '{model_name}' on {device}")

        except Exception as e:
            self.logger.error(f"Failed to load model '{model_name}': {e}")
            raise

        # Statistics tracking
        self.total_requests = 0
        self.cache_hits = 0
        self.cache_misses = 0

        # Estimated cost per embedding (for tracking, approximate)
        # This is a rough estimate - actual costs depend on model and infrastructure
        self.estimated_cost_per_embedding = float(
            os.getenv("EMBEDDING_COST_PER_EMBEDDING", "0.000001")
        )
        self.cache_ttl_seconds = int(os.getenv("EMBEDDING_CACHE_TTL_SECONDS", "0"))

    def _hash_text(self, text: str) -> str:
        """
        Generate a hash key for text content.

        Args:
            text: Text to hash

        Returns:
            SHA256 hash as hexadecimal string
        """
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _get_cache_key(self, text: str) -> str:
        """
        Get Redis cache key for a text.

        Args:
            text: Text content

        Returns:
            Cache key string
        """
        text_hash = self._hash_text(text)
        return f"{CACHE_KEY_PREFIX}{text_hash}"

    def _get_from_cache(self, text: str) -> Optional[List[float]]:
        """
        Retrieve embedding from cache.

        Args:
            text: Text content

        Returns:
            Embedding vector or None if not in cache
        """
        if not self.redis_client:
            return None

        try:
            cache_key = self._get_cache_key(text)
            cached_data = self.redis_client.get(cache_key)

            if cached_data:
                embedding = json.loads(cached_data)
                self.logger.debug(f"Cache hit for text hash: {self._hash_text(text)[:8]}")
                return embedding
            else:
                self.logger.debug(f"Cache miss for text hash: {self._hash_text(text)[:8]}")
                return None

        except Exception as e:
            self.logger.warning(f"Error retrieving from cache: {e}")
            return None

    def _save_to_cache(self, text: str, embedding: List[float]) -> None:
        """
        Save embedding to cache.

        Args:
            text: Text content
            embedding: Embedding vector
        """
        if not self.redis_client:
            return

        try:
            cache_key = self._get_cache_key(text)
            # Convert numpy array to list if needed
            if isinstance(embedding, np.ndarray):
                embedding = embedding.tolist()

            # Store as JSON
            payload = json.dumps(embedding)
            if self.cache_ttl_seconds > 0:
                self.redis_client.setex(cache_key, self.cache_ttl_seconds, payload)
            else:
                self.redis_client.set(cache_key, payload)
            self.logger.debug(f"Cached embedding for text hash: {self._hash_text(text)[:8]}")

        except Exception as e:
            self.logger.warning(f"Error saving to cache: {e}")

    async def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text (async).

        Args:
            text: Text to embed

        Returns:
            Embedding vector as list of floats

        Raises:
            ValueError: If text is empty
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        self.total_requests += 1

        # Try cache first
        cached_embedding = self._get_from_cache(text)
        if cached_embedding:
            self.cache_hits += 1
            return cached_embedding

        # Cache miss - generate embedding
        self.cache_misses += 1

        try:
            # Run embedding generation in thread pool (sentence-transformers is synchronous)
            embedding = await asyncio.to_thread(self.model.encode, text, normalize_embeddings=True)

            # Convert to list if numpy array
            if isinstance(embedding, np.ndarray):
                embedding = embedding.tolist()

            # Save to cache
            self._save_to_cache(text, embedding)

            self.logger.debug(f"Generated embedding for text (length: {len(text)} chars)")

            return embedding

        except Exception as e:
            self.logger.error(f"Error generating embedding: {e}", exc_info=True)
            raise

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batches (async).

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors

        Raises:
            ValueError: If texts list is empty
        """
        if not texts:
            raise ValueError("Texts list cannot be empty")

        self.total_requests += len(texts)

        embeddings: List[List[float]] = []
        texts_to_embed: List[str] = []
        indices_to_embed: List[int] = []

        # Check cache for each text
        for i, text in enumerate(texts):
            if not text or not text.strip():
                self.logger.warning(f"Empty text at index {i}, skipping")
                embeddings.append([])
                continue

            cached_embedding = self._get_from_cache(text)
            if cached_embedding:
                self.cache_hits += 1
                embeddings.append(cached_embedding)
            else:
                self.cache_misses += 1
                embeddings.append([])  # Placeholder
                texts_to_embed.append(text)
                indices_to_embed.append(i)

        # Generate embeddings for texts not in cache
        if texts_to_embed:
            try:
                # Process in batches
                batch_embeddings: List[List[float]] = []

                for batch_start in range(0, len(texts_to_embed), self.batch_size):
                    batch_end = min(batch_start + self.batch_size, len(texts_to_embed))
                    batch_texts = texts_to_embed[batch_start:batch_end]

                    # Run batch embedding in thread pool
                    batch_result = await asyncio.to_thread(
                        self.model.encode, batch_texts, normalize_embeddings=True, show_progress_bar=False
                    )

                    # Convert to list format
                    if isinstance(batch_result, np.ndarray):
                        batch_list = batch_result.tolist()
                    else:
                        batch_list = batch_result

                    batch_embeddings.extend(batch_list)

                    self.logger.debug(
                        f"Generated batch embeddings for {len(batch_texts)} texts "
                        f"(batch {batch_start // self.batch_size + 1})"
                    )

                # Fill in embeddings and cache them
                for i, embedding in enumerate(batch_embeddings):
                    original_idx = indices_to_embed[i]
                    original_text = texts_to_embed[i]

                    # Convert to list if needed
                    if isinstance(embedding, np.ndarray):
                        embedding = embedding.tolist()

                    embeddings[original_idx] = embedding
                    self._save_to_cache(original_text, embedding)

            except Exception as e:
                self.logger.error(f"Error generating batch embeddings: {e}", exc_info=True)
                raise

        return embeddings

    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get caching statistics.

        Returns:
            Dictionary with cache statistics including:
            - hit_rate: Cache hit rate (0.0 to 1.0)
            - total_requests: Total number of embedding requests
            - cache_hits: Number of cache hits
            - cache_misses: Number of cache misses
            - cost_saved: Estimated cost saved from caching
        """
        hit_rate = self.cache_hits / self.total_requests if self.total_requests > 0 else 0.0
        cost_saved = self.cache_hits * self.estimated_cost_per_embedding

        return {
            "hit_rate": hit_rate,
            "total_requests": self.total_requests,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cost_saved": cost_saved,
            "cache_enabled": self.redis_client is not None,
            "model_name": self.model_name,
            "batch_size": self.batch_size,
        }

    def reset_stats(self) -> None:
        """Reset caching statistics."""
        self.total_requests = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.logger.info("Cache statistics reset")
