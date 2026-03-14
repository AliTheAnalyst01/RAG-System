"""Integration tests for API endpoints with mocked pipeline."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi.testclient import TestClient

from rag_system import api
from rag_system.models import RAGResponse


class FakeRedis:
    def __init__(self):
        self.store = {}

    def ping(self):
        return True

    def get(self, key):
        return self.store.get(key)

    def setex(self, key, _ttl, value):
        if isinstance(value, str):
            value = value.encode("utf-8")
        self.store[key] = value


class FakeVectorStore:
    def get_stats(self):
        return {"collection_name": "test", "exists": True, "total_chunks": 1}


class FakeEmbeddingManager:
    def get_cache_stats(self):
        return {"hit_rate": 0.5}


class FakePipeline:
    def __init__(self):
        self.embedding_manager = FakeEmbeddingManager()
        self.llm_client = None
        self.reranker = None
        self.vector_store = FakeVectorStore()

    async def answer_query(self, query: str) -> RAGResponse:
        return RAGResponse(
            answer=f"Echo: {query}",
            sources=[{"rank": 1, "chunk_id": "c1", "content_preview": "preview"}],
            confidence_score=0.9,
            retrieval_time=0.01,
            reranking_time=0.0,
            generation_time=0.02,
            total_time=0.03,
            metadata={"query": query},
        )

    def get_pipeline_stats(self):
        return {"total_queries": 1, "successful_queries": 1, "failed_queries": 0}


def test_health_endpoint():
    api._pipeline = FakePipeline()
    api._redis_client = FakeRedis()
    client = TestClient(api.app)

    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] in {"healthy", "degraded"}
    assert "components" in payload


def test_query_endpoint_caches_response():
    api._pipeline = FakePipeline()
    api._redis_client = FakeRedis()
    client = TestClient(api.app)

    payload = {"query": "test query", "top_k": 5, "enable_reranking": False, "timeout": 30}
    response = client.post("/query", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["answer"].startswith("Echo:")
    assert data["cached"] is False

    cached_response = client.post("/query", json=payload)
    cached_data = cached_response.json()
    assert cached_data["cached"] is True


def test_stats_endpoint():
    api._pipeline = FakePipeline()
    api._redis_client = FakeRedis()
    client = TestClient(api.app)

    response = client.get("/stats")
    assert response.status_code == 200
    payload = response.json()
    assert "pipeline_stats" in payload
    assert "embedding_stats" in payload


def test_metrics_endpoint():
    api._pipeline = FakePipeline()
    api._redis_client = FakeRedis()
    client = TestClient(api.app)

    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers.get("content-type", "")


def test_query_endpoint_requires_pipeline():
    api._pipeline = None
    api._redis_client = FakeRedis()
    client = TestClient(api.app)

    response = client.post("/query", json={"query": "test", "top_k": 3})
    assert response.status_code == 503
