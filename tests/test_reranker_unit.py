"""Unit tests for reranker with mocks."""

from __future__ import annotations

import pytest

from rag_system.models import Chunk, ScoredChunk
from rag_system.reranker import CrossEncoderReranker


class FakeCrossEncoder:
    def __init__(self, *_args, **_kwargs):
        pass

    def predict(self, pairs):
        return [float(len(pair[1])) for pair in pairs]


@pytest.mark.parametrize("top_k", [1, 2])
def test_reranker_orders_by_score(monkeypatch, top_k):
    monkeypatch.setattr("rag_system.reranker.CrossEncoder", FakeCrossEncoder)
    reranker = CrossEncoderReranker(model_name="fake-model", redis_client=None)

    chunks = [
        ScoredChunk(
            chunk=Chunk(
                content="short",
                parent_doc_id="doc-1",
                chunk_index=0,
                token_count=1,
                metadata={},
                chunk_id="c1",
            ),
            score=0.1,
        ),
        ScoredChunk(
            chunk=Chunk(
                content="much longer content",
                parent_doc_id="doc-2",
                chunk_index=0,
                token_count=3,
                metadata={},
                chunk_id="c2",
            ),
            score=0.1,
        ),
    ]

    results = reranker.rerank("query", chunks, top_k=top_k)
    assert len(results) == top_k
    assert results[0].chunk.chunk_id == "c2"
