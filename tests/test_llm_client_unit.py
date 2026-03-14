"""Unit tests for LLM client with mocks."""

from __future__ import annotations

import pytest

from rag_system.llm_client import LLMClient
from rag_system.models import Chunk, ScoredChunk


class FakeResponse:
    def __init__(self, text: str):
        self.text = text


class FakeModel:
    def generate_content(self, _prompt: str):
        return FakeResponse("Answer [Source 1]")


class FakeGenAI:
    def __init__(self):
        self.configured = False

    def configure(self, api_key: str):
        self.configured = True

    def GenerativeModel(self, _model_name: str):
        return FakeModel()


@pytest.mark.asyncio
async def test_llm_generate_answer(monkeypatch):
    fake_genai = FakeGenAI()
    monkeypatch.setattr("rag_system.llm_client.genai", fake_genai)

    client = LLMClient(api_key="test-key", model_name="fake-model")
    chunk = Chunk(
        content="context",
        parent_doc_id="doc-1",
        chunk_index=0,
        token_count=1,
        metadata={"filename": "a.txt", "source": "tests"},
        chunk_id="c1",
    )
    response = await client.generate_answer(
        "question", [ScoredChunk(chunk=chunk, score=1.0, rank=1)]
    )
    assert "Answer" in response
    stats = client.get_cost_stats()
    assert stats["total_requests"] == 1


def test_llm_health_check(monkeypatch):
    fake_genai = FakeGenAI()
    monkeypatch.setattr("rag_system.llm_client.genai", fake_genai)
    client = LLMClient(api_key="test-key", model_name="fake-model")
    assert client.health_check() is True
