"""Tests for embedding generation and caching."""

from __future__ import annotations

import json

import pytest

from rag_system.embedding_manager import EmbeddingManager


class FakeRedis:
    def __init__(self):
        self.store = {}

    def ping(self):
        return True

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value):
        if isinstance(value, str):
            value = value.encode("utf-8")
        self.store[key] = value

    def setex(self, key, _ttl, value):
        self.set(key, value)


class FakeSentenceTransformer:
    def __init__(self, *_args, **_kwargs):
        pass

    def encode(self, inputs, normalize_embeddings=True, show_progress_bar=False):
        if isinstance(inputs, list):
            return [[0.1, 0.2, 0.3] for _ in inputs]
        return [0.1, 0.2, 0.3]


@pytest.mark.asyncio
async def test_embed_text_caches(monkeypatch):
    monkeypatch.setattr(
        "rag_system.embedding_manager.SentenceTransformer", FakeSentenceTransformer
    )
    redis_client = FakeRedis()
    manager = EmbeddingManager(redis_client=redis_client, model_name="fake-model")

    text = "hello world"
    embedding1 = await manager.embed_text(text)
    embedding2 = await manager.embed_text(text)

    assert embedding1 == embedding2
    assert manager.cache_hits == 1
    assert manager.cache_misses == 1


@pytest.mark.asyncio
async def test_embed_batch_caches(monkeypatch):
    monkeypatch.setattr(
        "rag_system.embedding_manager.SentenceTransformer", FakeSentenceTransformer
    )
    redis_client = FakeRedis()
    manager = EmbeddingManager(redis_client=redis_client, model_name="fake-model")

    texts = ["alpha", "beta", "gamma"]
    embeddings1 = await manager.embed_batch(texts)
    embeddings2 = await manager.embed_batch(texts)

    assert embeddings1 == embeddings2
    assert manager.cache_hits >= len(texts)


@pytest.mark.asyncio
async def test_embed_text_requires_non_empty(monkeypatch):
    monkeypatch.setattr(
        "rag_system.embedding_manager.SentenceTransformer", FakeSentenceTransformer
    )
    manager = EmbeddingManager(redis_client=FakeRedis(), model_name="fake-model")
    with pytest.raises(ValueError):
        await manager.embed_text(" ")
