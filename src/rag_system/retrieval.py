"""Hybrid retrieval system combining BM25 and semantic search."""

import json
import logging
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi

from .embedding_manager import EmbeddingManager
from .models import Chunk, ScoredChunk
from .vector_store import WeaviateStore

# Configure logger
logger = logging.getLogger(__name__)


class BaseRetriever(ABC):
    """Abstract base class for retrievers."""

    @abstractmethod
    def index_documents(self, chunks: List[Chunk]) -> None:
        """Index documents for retrieval."""
        pass

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 20) -> List[ScoredChunk]:
        """Retrieve documents matching the query."""
        pass


class BM25Retriever(BaseRetriever):
    """BM25-based keyword retrieval."""

    def __init__(self):
        """Initialize BM25 retriever."""
        self.logger = logging.getLogger(self.__class__.__name__)
        self.bm25: Optional[BM25Okapi] = None
        self.chunks: List[Chunk] = []
        self.chunk_id_to_index: Dict[str, int] = {}
        self._indexed = False

    def index_documents(self, chunks: List[Chunk]) -> None:
        """
        Build BM25 index from chunks.

        Args:
            chunks: List of Chunk objects to index
        """
        if not chunks:
            raise ValueError("Cannot index empty chunk list")

        self.logger.info(f"Indexing {len(chunks)} chunks for BM25 retrieval")

        self.chunks = chunks
        self.chunk_id_to_index = {chunk.chunk_id: i for i, chunk in enumerate(chunks)}

        # Tokenize chunks for BM25
        tokenized_corpus = []
        for chunk in chunks:
            # Simple tokenization (split on whitespace)
            tokens = chunk.content.lower().split()
            tokenized_corpus.append(tokens)

        # Build BM25 index
        self.bm25 = BM25Okapi(tokenized_corpus)
        self._indexed = True

        self.logger.info(f"Successfully indexed {len(chunks)} chunks for BM25")

    def retrieve(self, query: str, top_k: int = 20) -> List[ScoredChunk]:
        """
        Retrieve chunks using BM25.

        Args:
            query: Query string
            top_k: Number of results to return

        Returns:
            List of ScoredChunk objects sorted by score (descending)
        """
        if not self._indexed:
            raise ValueError("BM25 index not built. Call index_documents() first.")

        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        self.logger.debug(f"BM25 retrieval: query='{query}', top_k={top_k}")

        # Tokenize query
        query_tokens = query.lower().split()

        # Get BM25 scores
        scores = self.bm25.get_scores(query_tokens)

        # Create scored chunks
        scored_chunks = []
        for i, (chunk, score) in enumerate(zip(self.chunks, scores)):
            scored_chunk = ScoredChunk(
                chunk=chunk,
                score=float(score),
                bm25_score=float(score),
                rank=i + 1,
            )
            scored_chunks.append(scored_chunk)

        # Sort by score (descending) and take top_k
        scored_chunks.sort(key=lambda x: x.score, reverse=True)
        top_results = scored_chunks[:top_k]

        self.logger.info(
            f"BM25 retrieval returned {len(top_results)} results "
            f"(top score: {top_results[0].score:.4f} if results exist)"
        )

        return top_results


class VectorRetriever(BaseRetriever):
    """Vector-based semantic retrieval using Weaviate."""

    def __init__(self, vector_store: WeaviateStore, embedding_manager: EmbeddingManager):
        """
        Initialize vector retriever.

        Args:
            vector_store: WeaviateStore instance
            embedding_manager: EmbeddingManager instance
        """
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager
        self.logger = logging.getLogger(self.__class__.__name__)
        # Check if Weaviate already has documents indexed
        try:
            stats = self.vector_store.get_stats()
            self._indexed = stats.get("total_chunks", 0) > 0
            if self._indexed:
                self.logger.info(f"Vector retriever initialized with {stats.get('total_chunks', 0)} chunks in Weaviate")
        except Exception as e:
            self.logger.warning(f"Could not check Weaviate stats: {e}. Assuming not indexed.")
            self._indexed = False

    async def index_documents(self, chunks: List[Chunk]) -> None:
        """
        Index chunks in vector store.

        Args:
            chunks: List of Chunk objects to index
        """
        if not chunks:
            raise ValueError("Cannot index empty chunk list")

        self.logger.info(f"Indexing {len(chunks)} chunks for vector retrieval")

        # Generate embeddings
        texts = [chunk.content for chunk in chunks]
        embeddings = await self.embedding_manager.embed_batch(texts)

        # Add to vector store
        added_count = self.vector_store.add_chunks(chunks, embeddings)

        self._indexed = True
        self.logger.info(f"Successfully indexed {added_count} chunks in vector store")

    async def retrieve(self, query: str, top_k: int = 20) -> List[ScoredChunk]:
        """
        Retrieve chunks using vector similarity.

        Args:
            query: Query string
            top_k: Number of results to return

        Returns:
            List of ScoredChunk objects sorted by score (descending)
        """
        if not self._indexed:
            raise ValueError("Vector index not built. Call index_documents() first.")

        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        self.logger.debug(f"Vector retrieval: query='{query}', top_k={top_k}")

        # Generate query embedding
        query_embedding = await self.embedding_manager.embed_text(query)

        # Search in vector store
        results = self.vector_store.semantic_search(query_embedding, top_k=top_k)

        # Convert to ScoredChunk objects
        # Note: Weaviate returns distance, we convert to similarity score (1 - distance)
        scored_chunks = []
        for i, result in enumerate(results):
            distance = result.get("distance", 1.0)
            # Convert distance to similarity score (closer to 1.0 is better)
            similarity_score = 1.0 - distance if distance is not None else 0.0

            # Reconstruct chunk from result
            chunk = Chunk(
                content=result["content"],
                chunk_id=result["chunk_id"],
                parent_doc_id=result["doc_id"],
                chunk_index=result.get("chunk_index", 0),
                token_count=result.get("token_count", 0),
                metadata=result.get("metadata", {}),
            )

            scored_chunk = ScoredChunk(
                chunk=chunk,
                score=similarity_score,
                vector_score=similarity_score,
                rank=i + 1,
            )
            scored_chunks.append(scored_chunk)

        self.logger.info(
            f"Vector retrieval returned {len(scored_chunks)} results "
            f"(top score: {scored_chunks[0].score:.4f} if results exist)"
        )

        return scored_chunks


class HybridRetriever:
    """Hybrid retrieval combining BM25 and vector search with RRF."""

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        vector_retriever: VectorRetriever,
        bm25_weight: float = 0.3,
        vector_weight: float = 0.7,
        rrf_k: int = 60,
    ):
        """
        Initialize hybrid retriever.

        Args:
            bm25_retriever: BM25Retriever instance
            vector_retriever: VectorRetriever instance
            bm25_weight: Weight for BM25 scores (default: 0.3)
            vector_weight: Weight for vector scores (default: 0.7)
            rrf_k: RRF constant (default: 60)
        """
        if abs(bm25_weight + vector_weight - 1.0) > 0.001:
            raise ValueError(f"Weights must sum to 1.0, got {bm25_weight} + {vector_weight}")

        self.bm25_retriever = bm25_retriever
        self.vector_retriever = vector_retriever
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.rrf_k = rrf_k
        self.logger = logging.getLogger(self.__class__.__name__)

    async def index_documents(self, chunks: List[Chunk]) -> None:
        """
        Index documents in both retrievers.

        Args:
            chunks: List of Chunk objects to index
        """
        self.logger.info(f"Indexing {len(chunks)} chunks in hybrid retriever")

        # Index in BM25
        self.bm25_retriever.index_documents(chunks)

        # Index in vector store
        await self.vector_retriever.index_documents(chunks)

        self.logger.info("Successfully indexed documents in both retrievers")

    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """
        Normalize scores to [0, 1] range.

        Args:
            scores: List of scores

        Returns:
            List of normalized scores
        """
        if not scores:
            return []

        min_score = min(scores)
        max_score = max(scores)

        if max_score == min_score:
            # All scores are the same
            return [1.0] * len(scores)

        # Normalize to [0, 1]
        normalized = [(score - min_score) / (max_score - min_score) for score in scores]
        return normalized

    def _reciprocal_rank_fusion(
        self, bm25_results: List[ScoredChunk], vector_results: List[ScoredChunk]
    ) -> List[ScoredChunk]:
        """
        Combine results using Reciprocal Rank Fusion (RRF).

        Args:
            bm25_results: BM25 retrieval results
            vector_results: Vector retrieval results

        Returns:
            Combined and ranked results
        """
        # Create chunk_id to rank mappings
        bm25_ranks = {result.chunk.chunk_id: rank for rank, result in enumerate(bm25_results, 1)}
        vector_ranks = {result.chunk.chunk_id: rank for rank, result in enumerate(vector_results, 1)}

        # Collect all unique chunks
        all_chunk_ids = set(bm25_ranks.keys()) | set(vector_ranks.keys())

        # Calculate RRF scores
        rrf_scores = {}
        chunk_map = {}

        for chunk_id in all_chunk_ids:
            # Get RRF score from both retrievers
            bm25_rrf = 1.0 / (self.rrf_k + bm25_ranks.get(chunk_id, len(bm25_results) + 1))
            vector_rrf = 1.0 / (self.rrf_k + vector_ranks.get(chunk_id, len(vector_results) + 1))

            # Weighted combination
            combined_rrf = self.bm25_weight * bm25_rrf + self.vector_weight * vector_rrf

            rrf_scores[chunk_id] = combined_rrf

            # Get chunk object
            if chunk_id in bm25_ranks:
                chunk_obj = next(r.chunk for r in bm25_results if r.chunk.chunk_id == chunk_id)
            else:
                chunk_obj = next(r.chunk for r in vector_results if r.chunk.chunk_id == chunk_id)

            chunk_map[chunk_id] = chunk_obj

        # Create scored chunks
        scored_chunks = []
        for chunk_id, score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True):
            chunk = chunk_map[chunk_id]
            bm25_score = next(
                (r.bm25_score for r in bm25_results if r.chunk.chunk_id == chunk_id), None
            )
            vector_score = next(
                (r.vector_score for r in vector_results if r.chunk.chunk_id == chunk_id), None
            )

            scored_chunk = ScoredChunk(
                chunk=chunk,
                score=score,
                bm25_score=bm25_score,
                vector_score=vector_score,
            )
            scored_chunks.append(scored_chunk)

        return scored_chunks

    async def retrieve(self, query: str, top_k: int = 20) -> List[ScoredChunk]:
        """
        Retrieve chunks using hybrid search.

        Args:
            query: Query string
            top_k: Number of results to return

        Returns:
            List of ScoredChunk objects sorted by combined score (descending)
        """
        self.logger.info(f"Hybrid retrieval: query='{query}', top_k={top_k}")

        # Retrieve from both methods
        bm25_results = self.bm25_retriever.retrieve(query, top_k=top_k * 2)
        vector_results = await self.vector_retriever.retrieve(query, top_k=top_k * 2)

        self.logger.debug(
            f"BM25 returned {len(bm25_results)} results, "
            f"Vector returned {len(vector_results)} results"
        )

        # Log individual scores
        if bm25_results:
            self.logger.debug(
                f"BM25 top scores: {[f'{r.score:.4f}' for r in bm25_results[:3]]}"
            )
        if vector_results:
            self.logger.debug(
                f"Vector top scores: {[f'{r.score:.4f}' for r in vector_results[:3]]}"
            )

        # Combine using RRF
        combined_results = self._reciprocal_rank_fusion(bm25_results, vector_results)

        # Take top_k
        final_results = combined_results[:top_k]

        # Assign ranks
        for i, result in enumerate(final_results):
            result.rank = i + 1

        self.logger.info(
            f"Hybrid retrieval returned {len(final_results)} results "
            f"(top combined score: {final_results[0].score:.4f} if results exist)"
        )

        return final_results
