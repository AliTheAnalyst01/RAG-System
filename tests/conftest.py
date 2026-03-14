"""Shared pytest fixtures for RAG system tests."""

from __future__ import annotations

from typing import List

import pytest

from rag_system.models import Chunk, Document


@pytest.fixture()
def sample_document() -> Document:
    return Document(
        content="Alpha beta gamma. Delta epsilon zeta. Eta theta iota.",
        metadata={"filename": "sample.txt", "source": "tests"},
        doc_id="doc-1",
    )


@pytest.fixture()
def sample_chunks(sample_document: Document) -> List[Chunk]:
    return [
        Chunk(
            content="alpha beta gamma",
            parent_doc_id=sample_document.doc_id,
            chunk_index=0,
            token_count=3,
            metadata={"filename": "sample.txt"},
        ),
        Chunk(
            content="delta epsilon zeta",
            parent_doc_id=sample_document.doc_id,
            chunk_index=1,
            token_count=3,
            metadata={"filename": "sample.txt"},
        ),
        Chunk(
            content="eta theta iota",
            parent_doc_id=sample_document.doc_id,
            chunk_index=2,
            token_count=3,
            metadata={"filename": "sample.txt"},
        ),
    ]
