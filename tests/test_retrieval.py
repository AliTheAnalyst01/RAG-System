"""Unit tests for hybrid retrieval."""

from __future__ import annotations

from typing import List

import pytest

from rag_system.models import Chunk, ScoredChunk
from rag_system.retrieval import BM25Retriever, HybridRetriever


class FakeVectorRetriever:
    def __init__(self, results: List[ScoredChunk]):
        self.results = results

    async def retrieve(self, _query: str, top_k: int = 20) -> List[ScoredChunk]:
        return self.results[:top_k]


def make_chunk(doc_id: str, content: str, chunk_id: str) -> Chunk:
    return Chunk(
        content=content,
        parent_doc_id=doc_id,
        chunk_index=0,
        token_count=len(content.split()),
        metadata={"filename": doc_id},
        chunk_id=chunk_id,
    )


def test_bm25_retriever_basic(sample_chunks):
    bm25 = BM25Retriever()
    bm25.index_documents(sample_chunks)
    results = bm25.retrieve("alpha beta", top_k=2)
    assert results
    assert results[0].chunk.content.startswith("alpha")


@pytest.mark.asyncio
async def test_hybrid_retriever_rrf_combines(sample_chunks):
    bm25 = BM25Retriever()
    bm25.index_documents(sample_chunks)
    bm25_results = bm25.retrieve("alpha", top_k=2)

    vector_results = [
        ScoredChunk(chunk=sample_chunks[1], score=0.9, vector_score=0.9, rank=1),
        ScoredChunk(chunk=sample_chunks[2], score=0.8, vector_score=0.8, rank=2),
    ]

    hybrid = HybridRetriever(
        bm25_retriever=bm25,
        vector_retriever=FakeVectorRetriever(vector_results),
        bm25_weight=0.5,
        vector_weight=0.5,
    )

    results = await hybrid.retrieve("alpha", top_k=2)
    assert len(results) == 2
    assert all(isinstance(result, ScoredChunk) for result in results)
