"""End-to-end pipeline tests with fakes."""

from __future__ import annotations

import pytest

from rag_system.models import Chunk, RAGResponse, ScoredChunk
from rag_system.rag_pipeline import RAGPipeline


class FakeHybridRetriever:
    async def retrieve(self, query: str, top_k: int = 20):
        chunk = Chunk(
            content="sample content",
            parent_doc_id="doc-1",
            chunk_index=0,
            token_count=2,
            metadata={"filename": "sample.txt"},
            chunk_id="chunk-1",
        )
        return [ScoredChunk(chunk=chunk, score=1.0, rank=1)]


class FakeLLMClient:
    async def generate_answer(self, query, context_chunks, stream=False):
        return f"Answer for {query}"


@pytest.mark.asyncio
async def test_pipeline_answer_query_success():
    pipeline = RAGPipeline(
        hybrid_retriever=FakeHybridRetriever(),
        llm_client=FakeLLMClient(),
        retrieval_top_k=5,
        rerank_top_k=3,
        enable_reranking=False,
    )

    response = await pipeline.answer_query("What is RAG?")
    assert isinstance(response, RAGResponse)
    assert response.answer.startswith("Answer for")
    assert response.sources


@pytest.mark.asyncio
async def test_pipeline_rejects_empty_query():
    pipeline = RAGPipeline(hybrid_retriever=FakeHybridRetriever(), llm_client=FakeLLMClient())
    with pytest.raises(ValueError):
        await pipeline.answer_query(" ")


@pytest.mark.asyncio
async def test_pipeline_handles_missing_retriever():
    pipeline = RAGPipeline(hybrid_retriever=None, llm_client=FakeLLMClient())
    response = await pipeline.answer_query("test")
    assert "error" in response.metadata
