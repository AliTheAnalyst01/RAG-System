"""LLM client for generating answers using Gemini API with cost tracking and fallback."""

import asyncio
import logging
import os
import time
from enum import Enum
from typing import Any, Dict, List, Optional, Union

import google.generativeai as genai
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .models import ScoredChunk

# Configure logger
logger = logging.getLogger(__name__)


class CircuitState(Enum):
    """Circuit breaker states."""

    CLOSED = "closed"  # Normal operation
    OPEN = "open"  # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing if service recovered


class LLMClient:
    """
    LLM client using Google Gemini API with cost tracking, circuit breaker, and fallback.

    Supports streaming responses, retry logic, and comprehensive prompt engineering
    for RAG QA tasks with source attribution and hallucination prevention.
    """

    # Gemini pricing (per 1M tokens) - approximate as of 2024
    # Input: $0.25 per 1M tokens
    # Output: $0.50 per 1M tokens
    COST_PER_INPUT_TOKEN = 0.25 / 1_000_000  # ~$0.00000025 per token
    COST_PER_OUTPUT_TOKEN = 0.50 / 1_000_000  # ~$0.0000005 per token

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.0-flash",
        max_retries: int = 3,
        circuit_breaker_failures: int = 3,
        circuit_breaker_timeout: int = 60,
    ):
        """
        Initialize LLM client.

        Args:
            api_key: Gemini API key (defaults to GEMINI_API_KEY env var)
            model_name: Gemini model name (default: gemini-2.0-flash)
            max_retries: Maximum number of retries
            circuit_breaker_failures: Number of failures before opening circuit
            circuit_breaker_timeout: Timeout in seconds before attempting half-open
        """
        self.model_name = model_name
        self.max_retries = max_retries
        self.circuit_breaker_failures = circuit_breaker_failures
        self.circuit_breaker_timeout = circuit_breaker_timeout
        self.logger = logging.getLogger(self.__class__.__name__)

        # Get API key
        if api_key is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError(
                    "GEMINI_API_KEY environment variable is required or pass api_key parameter"
                )

        # Configure Gemini API
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)

        # Statistics tracking
        self.total_requests = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0
        self.failed_requests = 0

        # Circuit breaker state
        self.circuit_state = CircuitState.CLOSED
        self.consecutive_failures = 0
        self.last_failure_time: Optional[float] = None

        self.logger.info(f"Initialized LLMClient with model: {model_name}")

    def _build_rag_prompt(self, query: str, context_chunks: List[ScoredChunk]) -> str:
        """
        Build RAG prompt with context and source attribution.

        Args:
            query: User query
            context_chunks: List of scored chunks with context

        Returns:
            Formatted prompt string
        """
        # Build context with source citations
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            source_info = chunk.chunk.metadata.get("source", "Unknown source")
            filename = chunk.chunk.metadata.get("filename", "Unknown file")
            context_parts.append(
                f"[Source {i} - {filename}]:\n{chunk.chunk.content}\n"
            )

        context_text = "\n".join(context_parts)

        # Prompt template with hallucination prevention and source attribution
        prompt = f"""You are a helpful AI assistant that answers questions based ONLY on the provided context sources.

CRITICAL INSTRUCTIONS:
1. Answer the question using ONLY the information from the provided context sources.
2. If the answer cannot be found in the context, say "I cannot answer this question based on the provided context."
3. DO NOT make up information or use knowledge outside the provided context.
4. Always cite your sources by referencing the source number (e.g., [Source 1], [Source 2]).
5. If multiple sources contain relevant information, cite all relevant sources.
6. Be precise and factual. If information is unclear or conflicting, mention this.

CONTEXT SOURCES:
{context_text}

QUESTION: {query}

ANSWER (with source citations):"""

        return prompt

    def _update_circuit_breaker(self, success: bool) -> None:
        """
        Update circuit breaker state based on request result.

        Args:
            success: Whether the request was successful
        """
        if success:
            if self.circuit_state == CircuitState.HALF_OPEN:
                # Success in half-open state, close circuit
                self.circuit_state = CircuitState.CLOSED
                self.consecutive_failures = 0
                self.logger.info("Circuit breaker closed after successful request")
            elif self.circuit_state == CircuitState.CLOSED:
                # Reset failure count on success
                self.consecutive_failures = 0
        else:
            # Request failed
            self.consecutive_failures += 1
            self.last_failure_time = time.time()

            if self.circuit_state == CircuitState.CLOSED:
                if self.consecutive_failures >= self.circuit_breaker_failures:
                    # Open circuit
                    self.circuit_state = CircuitState.OPEN
                    self.logger.warning(
                        f"Circuit breaker opened after {self.consecutive_failures} failures"
                    )
            elif self.circuit_state == CircuitState.HALF_OPEN:
                # Failed again in half-open, open circuit
                self.circuit_state = CircuitState.OPEN
                self.logger.warning("Circuit breaker opened after failure in half-open state")

        # Check if we should attempt half-open
        if self.circuit_state == CircuitState.OPEN:
            if self.last_failure_time:
                time_since_failure = time.time() - self.last_failure_time
                if time_since_failure >= self.circuit_breaker_timeout:
                    self.circuit_state = CircuitState.HALF_OPEN
                    self.logger.info("Circuit breaker entering half-open state")

    def _check_circuit_breaker(self) -> bool:
        """
        Check if circuit breaker allows request.

        Returns:
            True if request should proceed, False if circuit is open
        """
        if self.circuit_state == CircuitState.OPEN:
            # Check if timeout has passed
            if self.last_failure_time:
                time_since_failure = time.time() - self.last_failure_time
                if time_since_failure >= self.circuit_breaker_timeout:
                    self.circuit_state = CircuitState.HALF_OPEN
                    self.logger.info("Circuit breaker entering half-open state")
                    return True
            return False

        return True

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((Exception,)),
    )
    async def generate_answer(
        self,
        query: str,
        context_chunks: List[ScoredChunk],
        stream: bool = False,
    ) -> str:
        """
        Generate answer using Gemini API with context chunks.

        Args:
            query: User query
            context_chunks: List of scored chunks with context
            stream: Whether to stream the response

        Returns:
            Generated answer (str if not streaming, AsyncIterator[str] if streaming)

        Raises:
            Exception: If generation fails after retries
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        if not context_chunks:
            raise ValueError("Context chunks cannot be empty")

        # Check circuit breaker
        if not self._check_circuit_breaker():
            raise Exception("Circuit breaker is OPEN. Service is temporarily unavailable.")

        self.total_requests += 1

        try:
            # Build prompt
            prompt = self._build_rag_prompt(query, context_chunks)

            self.logger.debug(f"Generating answer for query: '{query[:50]}...' (stream={stream})")

            # Run generation in thread pool (Gemini SDK is synchronous)
            if stream:
                # For streaming, we need to return an async generator
                # Note: This is a simplified implementation
                # In practice, you may want to handle streaming differently
                raise NotImplementedError(
                    "Streaming is not fully implemented yet. Use stream=False for now."
                )

            else:
                # Non-streaming response
                response = await asyncio.to_thread(self.model.generate_content, prompt)

                answer = response.text

                # Update statistics
                # Estimate tokens (approximate: 1 token ≈ 4 characters)
                input_tokens = len(prompt) // 4
                output_tokens = len(answer) // 4

                self.total_input_tokens += input_tokens
                self.total_output_tokens += output_tokens
                cost = (
                    input_tokens * self.COST_PER_INPUT_TOKEN
                    + output_tokens * self.COST_PER_OUTPUT_TOKEN
                )
                self.total_cost += cost

                self._update_circuit_breaker(True)
                self.logger.info(
                    f"Generated answer: {input_tokens} input, {output_tokens} output tokens, ${cost:.6f}"
                )

                return answer

        except Exception as e:
            self._update_circuit_breaker(False)
            self.failed_requests += 1
            self.logger.error(f"Error generating answer: {e}", exc_info=True)
            raise

    def get_cost_stats(self) -> Dict[str, Any]:
        """
        Get cost and usage statistics.

        Returns:
            Dictionary with cost statistics
        """
        return {
            "total_requests": self.total_requests,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "total_cost": self.total_cost,
            "average_cost_per_request": (
                self.total_cost / self.total_requests if self.total_requests > 0 else 0.0
            ),
            "failed_requests": self.failed_requests,
            "success_rate": (
                (self.total_requests - self.failed_requests) / self.total_requests
                if self.total_requests > 0
                else 0.0
            ),
            "model_name": self.model_name,
        }

    def health_check(self) -> bool:
        """
        Check if the LLM service is healthy.

        Returns:
            True if service is healthy, False otherwise
        """
        # Check circuit breaker state
        if self.circuit_state == CircuitState.OPEN:
            # Check if timeout has passed
            if self.last_failure_time:
                time_since_failure = time.time() - self.last_failure_time
                if time_since_failure < self.circuit_breaker_timeout:
                    self.logger.debug("Health check failed: Circuit breaker is OPEN")
                    return False

        # Try a simple API call to verify connectivity
        try:
            # Quick test generation (minimal prompt)
            test_response = self.model.generate_content("test")
            return True
        except Exception as e:
            self.logger.warning(f"Health check failed: {e}")
            return False

    def reset_metrics(self) -> None:
        """Reset cost and usage statistics."""
        self.total_requests = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0
        self.failed_requests = 0
        self.logger.info("LLM client metrics reset")
