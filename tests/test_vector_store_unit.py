"""Unit tests for WeaviateStore with mocked client."""

from __future__ import annotations

import pytest

from rag_system.vector_store import WeaviateStore


class FakeAggregate:
    def over_all(self, total_count=True):
        class Result:
            total_count = 3

        return Result()


class FakeQuery:
    def near_vector(self, **_kwargs):
        class Obj:
            def __init__(self):
                self.properties = {
                    "chunk_id": "c1",
                    "doc_id": "d1",
                    "content": "text",
                    "chunk_index": 0,
                    "token_count": 1,
                    "metadata": "{}",
                }

                class Meta:
                    distance = 0.1

                self.metadata = Meta()

        class Response:
            objects = [Obj()]

        return Response()


class FakeCollection:
    def __init__(self):
        self.aggregate = FakeAggregate()
        self.query = FakeQuery()
        self.added = []
        self.batch = self._Batch(self)

    class _Batch:
        def __init__(self, target):
            self._target = target

        def dynamic(self):
            target = self._target

            class Context:
                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return False

                def add_object(self, **kwargs):
                    target.added.append(kwargs)
                    return None

            return Context()


class FakeCollections:
    def __init__(self):
        self._exists = set()
        self._collection = FakeCollection()

    def exists(self, name):
        return name in self._exists

    def create(self, name, **_kwargs):
        self._exists.add(name)

    def get(self, _name):
        return self._collection

    def delete(self, name):
        self._exists.discard(name)


class FakeClient:
    def __init__(self):
        self.collections = FakeCollections()

    def is_ready(self):
        return True

    def close(self):
        return None


def test_weaviate_store_stats(monkeypatch):
    monkeypatch.setattr("rag_system.vector_store.weaviate.connect_to_local", lambda **_kw: FakeClient())
    store = WeaviateStore(url="http://localhost:8080", collection_name="TestCollection")
    store.client.collections.create("TestCollection")
    stats = store.get_stats()
    assert stats["exists"] is True
    assert stats["total_chunks"] == 3


def test_weaviate_store_search(monkeypatch):
    monkeypatch.setattr("rag_system.vector_store.weaviate.connect_to_local", lambda **_kw: FakeClient())
    store = WeaviateStore(url="http://localhost:8080", collection_name="TestCollection")
    results = store.semantic_search([0.1, 0.2], top_k=1)
    assert results
    assert results[0]["chunk_id"] == "c1"


def test_weaviate_store_add_delete(monkeypatch):
    from rag_system.models import Chunk

    monkeypatch.setattr("rag_system.vector_store.weaviate.connect_to_local", lambda **_kw: FakeClient())
    store = WeaviateStore(url="http://localhost:8080", collection_name="TestCollection")
    store.create_schema(vector_dimension=3)

    chunks = [
        Chunk(
            content="text",
            parent_doc_id="doc-1",
            chunk_index=0,
            token_count=1,
            metadata={},
            chunk_id="c1",
        )
    ]
    embeddings = [[0.1, 0.2, 0.3]]
    added = store.add_chunks(chunks, embeddings)
    assert added == 1

    store.delete_collection()
    assert store.client.collections.exists("TestCollection") is False
