"""Prometheus metrics collection for RAG system."""

import functools
import logging
import time
from contextlib import contextmanager
from threading import Lock
from typing import Any, Callable, Dict, Optional

from prometheus_client import Counter, Gauge, Histogram

# Configure logger
logger = logging.getLogger(__name__)


class MetricsCollector:
    """
    Singleton class for collecting Prometheus metrics.

    Tracks various metrics for the RAG system including queries, cache performance,
    LLM calls, latencies, and custom metrics.
    """

    _instance: Optional["MetricsCollector"] = None
    _lock: Lock = Lock()

    def __new__(cls) -> "MetricsCollector":
        """Create singleton instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize metrics collector (only once for singleton)."""
        if self._initialized:
            return

        self._initialized = True
        self.logger = logging.getLogger(self.__class__.__name__)

        # Counter metrics
        # Total number of queries processed
        self.total_queries = Counter(
            "rag_total_queries",
            "Total number of queries processed",
            ["endpoint", "status"],
        )

        # Cache hit count
        self.cache_hits = Counter(
            "rag_cache_hits",
            "Total number of cache hits",
            ["cache_type"],  # embedding, reranking, response
        )

        # Cache miss count
        self.cache_misses = Counter(
            "rag_cache_misses",
            "Total number of cache misses",
            ["cache_type"],  # embedding, reranking, response
        )

        # LLM API calls
        self.llm_calls = Counter(
            "rag_llm_calls",
            "Total number of LLM API calls",
            ["model_used", "status"],  # success, error
        )

        # Total errors
        self.errors_total = Counter(
            "rag_errors_total",
            "Total number of errors",
            ["endpoint", "error_type"],  # validation, timeout, api_error, etc.
        )

        # Histogram metrics
        # Query latency with buckets: 0.1s, 0.5s, 1s, 2s, 5s
        self.query_latency_seconds = Histogram(
            "rag_query_latency_seconds",
            "Query processing latency in seconds",
            ["endpoint", "status"],
            buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
        )

        # Retrieval latency
        self.retrieval_latency = Histogram(
            "rag_retrieval_latency_seconds",
            "Retrieval latency in seconds",
            ["retrieval_type"],  # hybrid, bm25, vector
            buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0],
        )

        # LLM latency
        self.llm_latency = Histogram(
            "rag_llm_latency_seconds",
            "LLM generation latency in seconds",
            ["model_used", "status"],
            buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
        )

        # Gauge metrics
        # Active requests being processed
        self.active_requests = Gauge(
            "rag_active_requests",
            "Number of active requests being processed",
            ["endpoint"],
        )

        # Cache size (approximate)
        self.cache_size = Gauge(
            "rag_cache_size",
            "Approximate size of cache in items",
            ["cache_type"],  # embedding, reranking, response
        )

        # Index size (number of chunks in index)
        self.index_size = Gauge(
            "rag_index_size",
            "Number of chunks in the index",
            ["index_type"],  # vector, bm25
        )

        # Custom metrics (using Gauge for derived metrics)
        # Cost per query in USD
        self.cost_per_query = Histogram(
            "rag_cost_per_query_usd",
            "Cost per query in USD",
            ["model_used"],
            buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0],
        )

        # Hallucination rate estimate (based on confidence scores)
        # Track queries with low confidence as potential hallucinations
        self.low_confidence_queries = Counter(
            "rag_low_confidence_queries",
            "Number of queries with low confidence scores",
            ["threshold"],  # <0.3, <0.5, <0.7
        )

        self.logger.info("MetricsCollector initialized")

    def increment_query(self, endpoint: str = "query", status: str = "success") -> None:
        """
        Increment total queries counter.

        Args:
            endpoint: Endpoint name (e.g., "query", "health")
            status: Query status (e.g., "success", "error", "timeout")
        """
        self.total_queries.labels(endpoint=endpoint, status=status).inc()

    def increment_cache_hit(self, cache_type: str = "response") -> None:
        """
        Increment cache hit counter.

        Args:
            cache_type: Type of cache (e.g., "embedding", "reranking", "response")
        """
        self.cache_hits.labels(cache_type=cache_type).inc()

    def increment_cache_miss(self, cache_type: str = "response") -> None:
        """
        Increment cache miss counter.

        Args:
            cache_type: Type of cache (e.g., "embedding", "reranking", "response")
        """
        self.cache_misses.labels(cache_type=cache_type).inc()

    def increment_llm_call(self, model_used: str = "unknown", status: str = "success") -> None:
        """
        Increment LLM call counter.

        Args:
            model_used: Model name (e.g., "gemini-2.0-flash")
            status: Call status (e.g., "success", "error")
        """
        self.llm_calls.labels(model_used=model_used, status=status).inc()

    def increment_error(self, endpoint: str = "query", error_type: str = "unknown") -> None:
        """
        Increment error counter.

        Args:
            endpoint: Endpoint name where error occurred
            error_type: Type of error (e.g., "validation", "timeout", "api_error")
        """
        self.errors_total.labels(endpoint=endpoint, error_type=error_type).inc()

    def observe_query_latency(self, latency: float, endpoint: str = "query", status: str = "success") -> None:
        """
        Observe query latency.

        Args:
            latency: Latency in seconds
            endpoint: Endpoint name
            status: Query status
        """
        self.query_latency_seconds.labels(endpoint=endpoint, status=status).observe(latency)

    def observe_retrieval_latency(self, latency: float, retrieval_type: str = "hybrid") -> None:
        """
        Observe retrieval latency.

        Args:
            latency: Latency in seconds
            retrieval_type: Type of retrieval (e.g., "hybrid", "bm25", "vector")
        """
        self.retrieval_latency.labels(retrieval_type=retrieval_type).observe(latency)

    def observe_llm_latency(self, latency: float, model_used: str = "unknown", status: str = "success") -> None:
        """
        Observe LLM latency.

        Args:
            latency: Latency in seconds
            model_used: Model name
            status: Call status
        """
        self.llm_latency.labels(model_used=model_used, status=status).observe(latency)

    def set_active_requests(self, count: float, endpoint: str = "query") -> None:
        """
        Set active requests gauge.

        Args:
            count: Number of active requests
            endpoint: Endpoint name
        """
        self.active_requests.labels(endpoint=endpoint).set(count)

    def increment_active_requests(self, endpoint: str = "query") -> None:
        """
        Increment active requests gauge.

        Args:
            endpoint: Endpoint name
        """
        self.active_requests.labels(endpoint=endpoint).inc()

    def decrement_active_requests(self, endpoint: str = "query") -> None:
        """
        Decrement active requests gauge.

        Args:
            endpoint: Endpoint name
        """
        self.active_requests.labels(endpoint=endpoint).dec()

    def set_cache_size(self, size: float, cache_type: str = "response") -> None:
        """
        Set cache size gauge.

        Args:
            size: Cache size in items
            cache_type: Type of cache
        """
        self.cache_size.labels(cache_type=cache_type).set(size)

    def set_index_size(self, size: float, index_type: str = "vector") -> None:
        """
        Set index size gauge.

        Args:
            size: Index size in chunks
            index_type: Type of index (e.g., "vector", "bm25")
        """
        self.index_size.labels(index_type=index_type).set(size)

    def observe_cost(self, cost: float, model_used: str = "unknown") -> None:
        """
        Observe cost per query.

        Args:
            cost: Cost in USD
            model_used: Model name
        """
        self.cost_per_query.labels(model_used=model_used).observe(cost)

    def track_low_confidence(self, confidence_score: float) -> None:
        """
        Track low confidence queries as potential hallucinations.

        Args:
            confidence_score: Confidence score (0.0-1.0)
        """
        if confidence_score < 0.3:
            self.low_confidence_queries.labels(threshold="<0.3").inc()
        elif confidence_score < 0.5:
            self.low_confidence_queries.labels(threshold="<0.5").inc()
        elif confidence_score < 0.7:
            self.low_confidence_queries.labels(threshold="<0.7").inc()


def track_endpoint_timing(endpoint_name: str = "unknown"):
    """
    Decorator to automatically track endpoint timing.

    Args:
        endpoint_name: Name of the endpoint for metrics

    Returns:
        Decorator function
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            metrics = MetricsCollector()
            metrics.increment_active_requests(endpoint_name)
            start_time = time.perf_counter()
            status = "success"

            try:
                result = await func(*args, **kwargs)
                return result
            except Exception as e:
                status = "error"
                error_type = type(e).__name__.lower()
                metrics.increment_error(endpoint_name, error_type)
                raise
            finally:
                latency = time.perf_counter() - start_time
                metrics.observe_query_latency(latency, endpoint_name, status)
                metrics.decrement_active_requests(endpoint_name)
                metrics.increment_query(endpoint_name, status)

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            metrics = MetricsCollector()
            metrics.increment_active_requests(endpoint_name)
            start_time = time.perf_counter()
            status = "success"

            try:
                result = func(*args, **kwargs)
                return result
            except Exception as e:
                status = "error"
                error_type = type(e).__name__.lower()
                metrics.increment_error(endpoint_name, error_type)
                raise
            finally:
                latency = time.perf_counter() - start_time
                metrics.observe_query_latency(latency, endpoint_name, status)
                metrics.decrement_active_requests(endpoint_name)
                metrics.increment_query(endpoint_name, status)

        # Return appropriate wrapper based on function type
        import asyncio

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper

    return decorator


@contextmanager
def track_timing(metric_name: str, labels: Optional[Dict[str, str]] = None):
    """
    Context manager for timing code blocks.

    Args:
        metric_name: Name of the metric to track
        labels: Optional labels for the metric

    Example:
        with track_timing("retrieval_latency", {"retrieval_type": "hybrid"}):
            # Code to time
            results = retrieve(query)
    """
    metrics = MetricsCollector()
    start_time = time.perf_counter()

    try:
        yield
    finally:
        latency = time.perf_counter() - start_time

        # Map metric names to methods
        if metric_name == "retrieval_latency":
            retrieval_type = labels.get("retrieval_type", "hybrid") if labels else "hybrid"
            metrics.observe_retrieval_latency(latency, retrieval_type)
        elif metric_name == "llm_latency":
            model_used = labels.get("model_used", "unknown") if labels else "unknown"
            status = labels.get("status", "success") if labels else "success"
            metrics.observe_llm_latency(latency, model_used, status)
        else:
            # Generic timing - use query latency
            endpoint = labels.get("endpoint", "unknown") if labels else "unknown"
            status = labels.get("status", "success") if labels else "success"
            metrics.observe_query_latency(latency, endpoint, status)


# Global metrics collector instance
_metrics_collector: Optional[MetricsCollector] = None


def get_metrics_collector() -> MetricsCollector:
    """
    Get the global metrics collector instance.

    Returns:
        MetricsCollector singleton instance
    """
    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = MetricsCollector()
    return _metrics_collector
