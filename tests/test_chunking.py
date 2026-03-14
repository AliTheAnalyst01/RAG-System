"""Unit tests for chunking strategies."""

import pytest

from rag_system.chunking import FixedSizeChunker, SemanticChunker, compare_chunking_strategies
from rag_system.models import Document


def test_fixed_chunker_invalid_args():
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=10, overlap=-1)
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=10, overlap=10)


def test_fixed_chunker_splits(sample_document: Document):
    chunker = FixedSizeChunker(chunk_size=16, overlap=4)
    chunks = chunker.chunk(sample_document)
    assert chunks
    assert all(chunk.parent_doc_id == sample_document.doc_id for chunk in chunks)
    assert chunks[0].chunk_index == 0


def test_fixed_chunker_empty_document():
    chunker = FixedSizeChunker(chunk_size=16, overlap=4)
    empty_doc = Document(content=" ", metadata={}, doc_id="empty-doc")
    chunks = chunker.chunk(empty_doc)
    assert chunks == []


def test_semantic_chunker_invalid_args():
    with pytest.raises(ValueError):
        SemanticChunker(min_chunk_size=0, max_chunk_size=10)
    with pytest.raises(ValueError):
        SemanticChunker(min_chunk_size=20, max_chunk_size=10)


def test_semantic_chunker_splits(sample_document: Document):
    chunker = SemanticChunker(min_chunk_size=2, max_chunk_size=8)
    chunks = chunker.chunk(sample_document)
    assert chunks
    assert all(chunk.parent_doc_id == sample_document.doc_id for chunk in chunks)


def test_compare_chunking_strategies(sample_document: Document):
    fixed_chunker = FixedSizeChunker(chunk_size=16, overlap=4)
    semantic_chunker = SemanticChunker(min_chunk_size=2, max_chunk_size=8)
    comparison = compare_chunking_strategies(sample_document, fixed_chunker, semantic_chunker)
    assert comparison["fixed_size"]["num_chunks"] >= 1
    assert comparison["semantic"]["num_chunks"] >= 1
