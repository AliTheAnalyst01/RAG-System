"""FastAPI application for RAG system."""

import asyncio
import hashlib
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import redis
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from .embedding_manager import EmbeddingManager
from .llm_client import LLMClient
from .models import RAGResponse
from .monitoring import get_metrics_collector, track_endpoint_timing, track_timing
from .rag_pipeline import RAGPipeline
from .reranker import CrossEncoderReranker
from .retrieval import BM25Retriever, HybridRetriever, VectorRetriever
from .vector_store import WeaviateStore

# Configure logger
logger = logging.getLogger(__name__)

# Initialize rate limiter
limiter = Limiter(key_func=get_remote_address)

# Cache TTL (seconds)
CACHE_TTL = int(os.getenv("RESPONSE_CACHE_TTL_SECONDS", "300"))

# Request timeout (seconds)
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "30.0"))

# Performance tuning (configurable via env)
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
HYBRID_BM25_WEIGHT = float(os.getenv("HYBRID_BM25_WEIGHT", "0.3"))
HYBRID_VECTOR_WEIGHT = float(os.getenv("HYBRID_VECTOR_WEIGHT", "0.7"))
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "20"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "5"))
REDIS_MAX_CONNECTIONS = int(os.getenv("REDIS_MAX_CONNECTIONS", "50"))


# Request/Response Models
class QueryRequest(BaseModel):
    """Request model for RAG query."""

    query: str = Field(..., min_length=1, max_length=1000, description="User query")
    top_k: Optional[int] = Field(5, ge=1, le=20, description="Number of results to return")
    enable_reranking: Optional[bool] = Field(True, description="Enable reranking")
    timeout: Optional[float] = Field(30.0, ge=1.0, le=60.0, description="Request timeout in seconds")
    return_debug_info: Optional[bool] = Field(False, description="Include debug information in response")


class QueryResponse(BaseModel):
    """Response model for RAG query."""

    answer: str = Field(..., description="Generated answer")
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="Source documents")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    retrieval_time: float = Field(..., description="Retrieval time in seconds")
    reranking_time: float = Field(..., description="Reranking time in seconds")
    generation_time: float = Field(..., description="Generation time in seconds")
    total_time: float = Field(..., description="Total time in seconds")
    request_id: str = Field(..., description="Request ID for tracking")
    cached: bool = Field(False, description="Whether response was cached")
    # Optional debug fields
    retrieved_docs: Optional[List[Dict[str, Any]]] = Field(None, description="Retrieved documents (debug)")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata (debug)")
    model: Optional[str] = Field(None, description="Model used for generation (debug)")
    tokens_in: Optional[int] = Field(None, description="Input tokens (debug)")
    tokens_out: Optional[int] = Field(None, description="Output tokens (debug)")
    cost: Optional[float] = Field(None, description="Cost in USD (debug)")
    precision: Optional[float] = Field(None, description="Precision score (debug)")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    components: Dict[str, str] = Field(..., description="Component health status")


class StatsResponse(BaseModel):
    """System statistics response."""

    pipeline_stats: Dict[str, Any] = Field(..., description="Pipeline statistics")
    embedding_stats: Dict[str, Any] = Field(..., description="Embedding statistics")
    llm_stats: Dict[str, Any] = Field(..., description="LLM statistics")
    reranker_stats: Dict[str, Any] = Field(..., description="Reranker statistics")


class ReindexRequest(BaseModel):
    """Request model for reindexing."""

    force: Optional[bool] = Field(False, description="Force reindexing even if already indexed")


class ErrorResponse(BaseModel):
    """Error response model."""

    error: str = Field(..., description="Error message")
    request_id: str = Field(..., description="Request ID")
    status_code: int = Field(..., description="HTTP status code")


# Global state
_pipeline: Optional[RAGPipeline] = None
_redis_client: Optional[redis.Redis] = None
_inflight_queries: Dict[str, asyncio.Task] = {}
_inflight_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    # Startup
    logger.info("Starting RAG API...")

    # Initialize Redis for caching
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    try:
        global _redis_client
        _redis_client = redis.Redis.from_url(
            redis_url, decode_responses=False, max_connections=REDIS_MAX_CONNECTIONS
        )
        _redis_client.ping()
        logger.info(f"Connected to Redis at {redis_url}")
    except Exception as e:
        logger.warning(f"Failed to connect to Redis: {e}. Caching disabled.")
        _redis_client = None

    # Initialize pipeline components
    try:
        # Initialize embedding manager
        embedding_manager = EmbeddingManager(
            model_name="all-MiniLM-L6-v2", batch_size=EMBEDDING_BATCH_SIZE
        )

        # Initialize vector store
        vector_store = WeaviateStore(collection_name="DocumentChunk")
        if not vector_store.client.collections.exists("DocumentChunk"):
            vector_store.create_schema()

        # Initialize retrievers
        bm25_retriever = BM25Retriever()
        vector_retriever = VectorRetriever(vector_store, embedding_manager)
        hybrid_retriever = HybridRetriever(
            bm25_retriever=bm25_retriever,
            vector_retriever=vector_retriever,
            bm25_weight=HYBRID_BM25_WEIGHT,
            vector_weight=HYBRID_VECTOR_WEIGHT,
        )

        # Initialize reranker
        reranker = CrossEncoderReranker(
            model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
            batch_size=32,
        )

        # Initialize LLM client
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            logger.warning("GEMINI_API_KEY not set. LLM client will not work.")
            llm_client = None
        else:
            llm_client = LLMClient(api_key=api_key, model_name="gemini-2.0-flash")

        # Initialize pipeline
        global _pipeline
        _pipeline = RAGPipeline(
            embedding_manager=embedding_manager,
            vector_store=vector_store,
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
            llm_client=llm_client,
            retrieval_top_k=RETRIEVAL_TOP_K,
            rerank_top_k=RERANK_TOP_K,
            enable_reranking=True,
        )

        logger.info("RAG pipeline initialized successfully")

    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}", exc_info=True)
        # Continue anyway - endpoints will return errors

    yield

    # Shutdown
    logger.info("Shutting down RAG API...")
    if _pipeline and _pipeline.vector_store:
        try:
            _pipeline.vector_store.close()
        except Exception as e:
            logger.warning(f"Error closing vector store: {e}")


# Create FastAPI app
app = FastAPI(
    title="RAG System API",
    description="Production-grade Retrieval-Augmented Generation (RAG) system API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# Add rate limiter
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request ID middleware
@app.middleware("http")
async def add_request_id(request: Request, call_next):
    """Add request ID to requests."""
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id

    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id

    return response


# Helper functions
def _get_pipeline() -> RAGPipeline:
    """Get the global pipeline instance."""
    if _pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Pipeline not initialized",
        )
    return _pipeline


def _get_cache_key(query: str) -> str:
    """Generate cache key for query."""
    query_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()
    return f"rag:response:{query_hash}"


def _get_cached_response(query: str) -> Optional[Dict[str, Any]]:
    """Get cached response for query."""
    if not _redis_client:
        return None

    try:
        cache_key = _get_cache_key(query)
        cached_data = _redis_client.get(cache_key)

        if cached_data:
            import json

            return json.loads(cached_data.decode("utf-8"))
    except Exception as e:
        logger.warning(f"Error retrieving from cache: {e}")

    return None


def _cache_response(query: str, response_data: Dict[str, Any]) -> None:
    """Cache response for query."""
    if not _redis_client:
        return

    try:
        cache_key = _get_cache_key(query)
        import json

        _redis_client.setex(
            cache_key, CACHE_TTL, json.dumps(response_data, default=str)
        )
    except Exception as e:
        logger.warning(f"Error caching response: {e}")


# Endpoints
@app.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Query RAG system",
    description="Process a query through the RAG pipeline and return an answer with sources",
)
@limiter.limit("100/minute")
@track_endpoint_timing("query")
async def query(
    request: Request,
    query_request: QueryRequest,
) -> QueryResponse:
    """
    Query the RAG system.

    Args:
        request: FastAPI request object
        query_request: Query request with query string and options

    Returns:
        QueryResponse with answer, sources, and metrics

    Raises:
        HTTPException: If query fails or timeout exceeded
    """
    request_id = request.state.request_id
    start_time = time.time()

    logger.info(f"[{request_id}] Processing query: '{query_request.query[:100]}...'")

    try:
        # Check cache
        cached_response = _get_cached_response(query_request.query)
        if cached_response:
            logger.info(f"[{request_id}] Returning cached response")
            cached_response["request_id"] = request_id
            cached_response["cached"] = True
            return QueryResponse(**cached_response)

        # Check timeout
        timeout = query_request.timeout or REQUEST_TIMEOUT

        # Get pipeline
        pipeline = _get_pipeline()

        async def _execute_query():
            try:
                import asyncio

                response = await asyncio.wait_for(
                    pipeline.answer_query(query_request.query), timeout=timeout
                )
            except asyncio.TimeoutError:
                logger.warning(f"[{request_id}] Request timeout after {timeout}s")
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail=f"Request timeout after {timeout} seconds",
                )

            response_data = {
                "answer": response.answer,
                "sources": response.sources,
                "confidence_score": response.confidence_score,
                "retrieval_time": response.retrieval_time,
                "reranking_time": response.reranking_time,
                "generation_time": response.generation_time,
                "total_time": response.total_time,
                "request_id": request_id,
                "cached": False,
            }
            
            # Include debug info if requested
            if query_request.return_debug_info:
                response_data["retrieved_docs"] = response.sources
                response_data["metadata"] = response.metadata
                # Extract metadata fields
                if response.metadata:
                    response_data["model"] = response.metadata.get("model")
                    response_data["tokens_in"] = response.metadata.get("tokens_in")
                    response_data["tokens_out"] = response.metadata.get("tokens_out")
                    response_data["cost"] = response.metadata.get("cost")
                    response_data["precision"] = response.metadata.get("precision")
            
            _cache_response(query_request.query, response_data)
            return response_data

        async with _inflight_lock:
            existing_task = _inflight_queries.get(query_request.query)
            if existing_task is None:
                task = asyncio.create_task(_execute_query())
                _inflight_queries[query_request.query] = task
            else:
                task = existing_task

        try:
            response_data = await task
        finally:
            async with _inflight_lock:
                if _inflight_queries.get(query_request.query) is task:
                    _inflight_queries.pop(query_request.query, None)

        logger.info(
            f"[{request_id}] Query processed successfully in {response_data.get('total_time', 0):.3f}s"
        )

        return QueryResponse(**response_data)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Query failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query processing failed: {str(e)}",
        )


@app.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Health check",
    description="Check the health status of the RAG system and its components",
)
@track_endpoint_timing("health")
async def health() -> HealthResponse:
    """
    Health check endpoint.

    Returns:
        HealthResponse with system status
    """
    components = {}

    # Check pipeline
    if _pipeline is None:
        components["pipeline"] = "not_initialized"
    else:
        components["pipeline"] = "ok"

    # Check LLM client
    if _pipeline and _pipeline.llm_client:
        try:
            is_healthy = _pipeline.llm_client.health_check()
            components["llm_client"] = "healthy" if is_healthy else "unhealthy"
        except Exception:
            components["llm_client"] = "error"
    else:
        components["llm_client"] = "not_initialized"

    # Check vector store
    if _pipeline and _pipeline.vector_store:
        try:
            # Simple check - try to get stats
            _pipeline.vector_store.get_stats()
            components["vector_store"] = "ok"
        except Exception:
            components["vector_store"] = "error"
    else:
        components["vector_store"] = "not_initialized"

    # Check Redis
    if _redis_client:
        try:
            _redis_client.ping()
            components["redis"] = "ok"
        except Exception:
            components["redis"] = "error"
    else:
        components["redis"] = "not_available"

    # Determine overall status
    all_ok = all(
        status in ("ok", "healthy", "not_available")
        for status in components.values()
    )
    overall_status = "healthy" if all_ok else "degraded"

    return HealthResponse(
        status=overall_status,
        version="1.0.0",
        components=components,
    )


@app.get(
    "/metrics",
    summary="Prometheus metrics",
    description="Get Prometheus metrics for monitoring",
)
async def metrics() -> Response:
    """
    Prometheus metrics endpoint.

    Returns:
        Prometheus metrics in text format
    """
    from prometheus_client import generate_latest

    metrics_data = generate_latest()
    return Response(content=metrics_data, media_type="text/plain")


@app.get(
    "/stats",
    response_model=StatsResponse,
    status_code=status.HTTP_200_OK,
    summary="System statistics",
    description="Get system statistics for monitoring and debugging",
)
@track_endpoint_timing("stats")
async def stats() -> StatsResponse:
    """
    Get system statistics.

    Returns:
        StatsResponse with pipeline, embedding, LLM, and reranker statistics
    """
    pipeline = _get_pipeline()

    pipeline_stats = pipeline.get_pipeline_stats()

    embedding_stats = {}
    if pipeline.embedding_manager:
        embedding_stats = pipeline.embedding_manager.get_cache_stats()

    llm_stats = {}
    if pipeline.llm_client:
        llm_stats = pipeline.llm_client.get_cost_stats()

    reranker_stats = {}
    if pipeline.reranker:
        reranker_stats = pipeline.reranker.get_metrics()

    return StatsResponse(
        pipeline_stats=pipeline_stats,
        embedding_stats=embedding_stats,
        llm_stats=llm_stats,
        reranker_stats=reranker_stats,
    )


@app.post(
    "/reindex",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Trigger reindexing",
    description="Load chunks from Weaviate and rebuild BM25 index",
)
async def reindex(request: Request, reindex_request: ReindexRequest) -> Dict[str, str]:
    """
    Trigger reindexing - loads chunks from Weaviate and rebuilds BM25 index.

    Args:
        request: FastAPI request object
        reindex_request: Reindexing request

    Returns:
        Status message
    """
    request_id = request.state.request_id

    logger.info(f"[{request_id}] Reindexing requested (force={reindex_request.force})")

    if not _pipeline:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Pipeline not initialized")

    try:
        # Fetch all chunks from Weaviate
        logger.info(f"[{request_id}] Fetching chunks from Weaviate...")
        chunk_dicts = _pipeline.vector_store.fetch_all_chunks()

        if not chunk_dicts:
            return {
                "status": "error",
                "message": "No chunks found in Weaviate. Please index documents first.",
                "request_id": request_id,
            }

        # Convert to Chunk objects
        from .models import Chunk
        chunks = []
        for chunk_dict in chunk_dicts:
            chunk = Chunk(
                content=chunk_dict["content"],
                chunk_id=chunk_dict["chunk_id"],
                parent_doc_id=chunk_dict["doc_id"],
                chunk_index=chunk_dict.get("chunk_index", 0),
                token_count=chunk_dict.get("token_count", 0),
                metadata=chunk_dict.get("metadata", {}),
            )
            chunks.append(chunk)

        logger.info(f"[{request_id}] Loaded {len(chunks)} chunks, building BM25 index...")

        # Build BM25 index
        _pipeline.hybrid_retriever.bm25_retriever.index_documents(chunks)

        logger.info(f"[{request_id}] Successfully rebuilt BM25 index with {len(chunks)} chunks")

        return {
            "status": "accepted",
            "message": f"Successfully rebuilt BM25 index with {len(chunks)} chunks",
            "request_id": request_id,
        }

    except Exception as e:
        logger.error(f"[{request_id}] Error during reindexing: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Reindexing failed: {str(e)}")


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Custom HTTP exception handler."""
    request_id = getattr(request.state, "request_id", "unknown")

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "request_id": request_id,
            "status_code": exc.status_code,
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """General exception handler."""
    request_id = getattr(request.state, "request_id", "unknown")

    logger.error(f"[{request_id}] Unhandled exception: {exc}", exc_info=True)

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "request_id": request_id,
            "status_code": status.HTTP_500_INTERNAL_SERVER_ERROR,
        },
    )
