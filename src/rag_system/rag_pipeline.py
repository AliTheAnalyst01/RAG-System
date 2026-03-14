"""Main RAG pipeline orchestrating all components."""

import logging
import time
from typing import Any, Dict, List, Optional

from .embedding_manager import EmbeddingManager
from .llm_client import LLMClient
from .models import Chunk, RAGResponse, ScoredChunk
from .reranker import CrossEncoderReranker
from .retrieval import HybridRetriever
from .vector_store import WeaviateStore

# Configure logger
logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Main RAG pipeline orchestrating the entire flow.

    Integrates embedding, retrieval, reranking, and LLM generation components
    to provide end-to-end question answering with source attribution.
    """

    def __init__(
        self,
        embedding_manager: Optional[EmbeddingManager] = None,
        vector_store: Optional[WeaviateStore] = None,
        hybrid_retriever: Optional[HybridRetriever] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        llm_client: Optional[LLMClient] = None,
        retrieval_top_k: int = 20,
        rerank_top_k: int = 5,
        enable_reranking: bool = True,
    ):
        """
        Initialize RAG pipeline.

        Args:
            embedding_manager: Embedding manager instance
            vector_store: Vector store instance (Weaviate)
            hybrid_retriever: Hybrid retriever instance
            reranker: Re-ranker instance
            llm_client: LLM client instance
            retrieval_top_k: Number of chunks to retrieve
            rerank_top_k: Number of chunks to rerank and pass to LLM
            enable_reranking: Whether to enable reranking
        """
        self.logger = logging.getLogger(self.__class__.__name__)

        # Initialize components or use provided ones
        self.embedding_manager = embedding_manager
        self.vector_store = vector_store
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.llm_client = llm_client

        # Pipeline configuration
        self.retrieval_top_k = retrieval_top_k
        self.rerank_top_k = rerank_top_k
        self.enable_reranking = enable_reranking

        # Statistics tracking
        self.total_queries = 0
        self.successful_queries = 0
        self.failed_queries = 0
        self.total_retrieval_time = 0.0
        self.total_reranking_time = 0.0
        self.total_generation_time = 0.0

        self.logger.info("Initialized RAGPipeline")

    async def answer_query(self, query: str) -> RAGResponse:
        """
        Answer a query using the complete RAG pipeline.

        Args:
            query: User query string

        Returns:
            RAGResponse with answer, sources, and metadata

        Raises:
            ValueError: If query is empty
            Exception: If pipeline fails critically
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        start_time = time.time()
        self.total_queries += 1

        self.logger.info(f"Processing query: '{query[:100]}...'")

        try:
            # Step 1: Optimize query
            optimized_query = self._optimize_query(query)
            self.logger.debug(f"Optimized query: '{optimized_query[:100]}...'")

            # Step 2: Hybrid retrieval
            retrieval_start = time.time()
            try:
                if not self.hybrid_retriever:
                    raise ValueError("Hybrid retriever not initialized")

                retrieved_chunks = await self.hybrid_retriever.retrieve(
                    optimized_query, top_k=self.retrieval_top_k
                )
                retrieval_time = time.time() - retrieval_start
                self.total_retrieval_time += retrieval_time

                self.logger.info(
                    f"Retrieved {len(retrieved_chunks)} chunks in {retrieval_time:.3f}s"
                )

                if not retrieved_chunks:
                    self.logger.warning("No chunks retrieved for query")
                    return self._create_empty_response(query, start_time)

            except Exception as e:
                self.logger.error(f"Retrieval failed: {e}", exc_info=True)
                self.failed_queries += 1
                retrieval_time = time.time() - retrieval_start
                # Continue with empty results for graceful degradation
                retrieved_chunks = []
                retrieval_time = 0.0

            # Step 3: Reranking (optional)
            reranking_start = time.time()
            reranked_chunks = retrieved_chunks

            if self.enable_reranking and retrieved_chunks and self.reranker:
                try:
                    reranked_chunks = self.reranker.rerank(
                        optimized_query, retrieved_chunks, top_k=self.rerank_top_k
                    )
                    reranking_time = time.time() - reranking_start
                    self.total_reranking_time += reranking_time

                    self.logger.info(
                        f"Reranked {len(retrieved_chunks)} chunks to "
                        f"{len(reranked_chunks)} in {reranking_time:.3f}s"
                    )

                except Exception as e:
                    self.logger.warning(f"Reranking failed, using original results: {e}")
                    reranking_time = time.time() - reranking_start
                    # Fall back to original retrieved chunks
                    reranked_chunks = retrieved_chunks[: self.rerank_top_k]
            else:
                reranking_time = 0.0
                # Take top-k if reranking disabled
                reranked_chunks = retrieved_chunks[: self.rerank_top_k]

            if not reranked_chunks:
                self.logger.warning("No chunks available for generation")
                return self._create_empty_response(query, start_time)

            # Step 4: LLM generation
            generation_start = time.time()
            try:
                if not self.llm_client:
                    raise ValueError("LLM client not initialized")

                # Convert ScoredChunk to list for LLM client
                answer = await self.llm_client.generate_answer(
                    optimized_query, reranked_chunks, stream=False
                )
                generation_time = time.time() - generation_start
                self.total_generation_time += generation_time

                self.logger.info(f"Generated answer in {generation_time:.3f}s")

            except Exception as e:
                self.logger.error(f"LLM generation failed: {e}", exc_info=True)
                self.failed_queries += 1
                generation_time = time.time() - generation_start
                # Return error response
                return self._create_error_response(
                    query, start_time, retrieval_time, reranking_time, generation_time, str(e)
                )

            # Step 5: Format response
            total_time = time.time() - start_time

            # Calculate confidence score (average of top reranked scores)
            confidence_score = (
                sum(chunk.score for chunk in reranked_chunks[:3]) / min(3, len(reranked_chunks))
                if reranked_chunks
                else 0.0
            )
            # Normalize to 0-1 range (scores may vary)
            confidence_score = min(1.0, max(0.0, confidence_score / 10.0))  # Rough normalization

            # Format sources
            sources = self._format_sources(reranked_chunks)

            response = RAGResponse(
                answer=answer,
                sources=sources,
                confidence_score=confidence_score,
                retrieval_time=retrieval_time,
                reranking_time=reranking_time,
                generation_time=generation_time,
                total_time=total_time,
                metadata={
                    "query": query,
                    "optimized_query": optimized_query,
                    "retrieved_count": len(retrieved_chunks),
                    "reranked_count": len(reranked_chunks),
                    "retrieval_top_k": self.retrieval_top_k,
                    "rerank_top_k": self.rerank_top_k,
                },
            )

            self.successful_queries += 1
            self.logger.info(
                f"Successfully processed query in {total_time:.3f}s "
                f"(confidence: {confidence_score:.3f})"
            )

            return response

        except Exception as e:
            self.failed_queries += 1
            total_time = time.time() - start_time
            self.logger.error(f"Pipeline failed: {e}", exc_info=True)
            return self._create_error_response(
                query, start_time, 0.0, 0.0, 0.0, str(e)
            )

    def _optimize_query(self, query: str) -> str:
        """
        Optimize query by expanding with synonyms/related terms.

        Args:
            query: Original query

        Returns:
            Optimized/enhanced query
        """
        # Simple query optimization - can be enhanced with synonym expansion
        # For now, just return the query as-is
        # In production, you could:
        # - Use wordnet for synonyms
        # - Use embedding similarity for related terms
        # - Expand acronyms
        # - Add context-specific terms

        optimized = query.strip()

        # Simple improvements: capitalize first letter, ensure question mark for questions
        if not optimized.endswith(("?", ".", "!")):
            # Try to detect if it's a question
            question_words = ["what", "how", "why", "when", "where", "who", "which"]
            if optimized.lower().split()[0] in question_words:
                optimized += "?"

        return optimized

    def _format_sources(self, chunks: List[ScoredChunk]) -> List[Dict[str, Any]]:
        """
        Format chunks into source information.

        Args:
            chunks: List of scored chunks

        Returns:
            List of source dictionaries
        """
        sources = []
        for i, scored_chunk in enumerate(chunks, 1):
            chunk = scored_chunk.chunk
            source_info = {
                "rank": i,
                "chunk_id": chunk.chunk_id,
                "content_preview": chunk.content[:200] + "..." if len(chunk.content) > 200 else chunk.content,
                "score": scored_chunk.score,
                "filename": chunk.metadata.get("filename", "Unknown"),
                "source": chunk.metadata.get("source", "Unknown"),
                "token_count": chunk.token_count,
            }
            sources.append(source_info)

        return sources

    def _create_empty_response(
        self, query: str, start_time: float
    ) -> RAGResponse:
        """
        Create an empty response when no chunks are retrieved.

        Args:
            query: Original query
            start_time: Pipeline start time

        Returns:
            RAGResponse with empty answer
        """
        total_time = time.time() - start_time

        return RAGResponse(
            answer="I cannot answer this question based on the available context.",
            sources=[],
            confidence_score=0.0,
            retrieval_time=0.0,
            reranking_time=0.0,
            generation_time=0.0,
            total_time=total_time,
            metadata={
                "query": query,
                "error": "No chunks retrieved",
                "retrieved_count": 0,
                "reranked_count": 0,
            },
        )

    def _create_error_response(
        self,
        query: str,
        start_time: float,
        retrieval_time: float,
        reranking_time: float,
        generation_time: float,
        error_message: str,
    ) -> RAGResponse:
        """
        Create an error response when pipeline fails.

        Args:
            query: Original query
            start_time: Pipeline start time
            retrieval_time: Retrieval time
            reranking_time: Reranking time
            generation_time: Generation time
            error_message: Error message

        Returns:
            RAGResponse with error information
        """
        total_time = time.time() - start_time

        return RAGResponse(
            answer=f"I encountered an error while processing your query: {error_message}",
            sources=[],
            confidence_score=0.0,
            retrieval_time=retrieval_time,
            reranking_time=reranking_time,
            generation_time=generation_time,
            total_time=total_time,
            metadata={
                "query": query,
                "error": error_message,
                "retrieved_count": 0,
                "reranked_count": 0,
            },
        )

    def get_pipeline_stats(self) -> Dict[str, Any]:
        """
        Get pipeline statistics.

        Returns:
            Dictionary with pipeline statistics
        """
        avg_retrieval_time = (
            self.total_retrieval_time / self.total_queries if self.total_queries > 0 else 0.0
        )
        avg_reranking_time = (
            self.total_reranking_time / self.total_queries if self.total_queries > 0 else 0.0
        )
        avg_generation_time = (
            self.total_generation_time / self.total_queries if self.total_queries > 0 else 0.0
        )
        success_rate = (
            self.successful_queries / self.total_queries if self.total_queries > 0 else 0.0
        )

        return {
            "total_queries": self.total_queries,
            "successful_queries": self.successful_queries,
            "failed_queries": self.failed_queries,
            "success_rate": success_rate,
            "avg_retrieval_time": avg_retrieval_time,
            "avg_reranking_time": avg_reranking_time,
            "avg_generation_time": avg_generation_time,
            "total_retrieval_time": self.total_retrieval_time,
            "total_reranking_time": self.total_reranking_time,
            "total_generation_time": self.total_generation_time,
            "retrieval_top_k": self.retrieval_top_k,
            "rerank_top_k": self.rerank_top_k,
            "enable_reranking": self.enable_reranking,
        }

    def reset_stats(self) -> None:
        """Reset pipeline statistics."""
        self.total_queries = 0
        self.successful_queries = 0
        self.failed_queries = 0
        self.total_retrieval_time = 0.0
        self.total_reranking_time = 0.0
        self.total_generation_time = 0.0
        self.logger.info("Pipeline statistics reset")
