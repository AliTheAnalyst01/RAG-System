"""Legacy detailed chunking comparison test."""

import os

import pytest

pytest.skip(
    "Legacy detailed chunking test not part of unit suite",
    allow_module_level=not os.getenv("RUN_INTEGRATION"),
)

from pathlib import Path

from rag_system.chunking import FixedSizeChunker, SemanticChunker, compare_chunking_strategies
from rag_system.document_loader import DocumentLoader

# Path to test documents
TEST_DOCS_DIR = Path(__file__).parent / "test_documents"


def test_chunking_comparison_detailed():
    """Compare chunking strategies on sample documents with detailed output."""
    # Initialize chunkers
    fixed_chunker = FixedSizeChunker(chunk_size=512, overlap=128)
    semantic_chunker = SemanticChunker(min_chunk_size=256, max_chunk_size=512)

    # Initialize document loader
    loader = DocumentLoader()

    # Load a sample document
    sample_file = TEST_DOCS_DIR / "long_sample.txt"

    if not sample_file.exists():
        sample_file = TEST_DOCS_DIR / "sample.md"

    if not sample_file.exists():
        print(f"⚠️  Sample file not found")
        return

    print("=" * 80)
    print("Testing Chunking Strategies - Detailed Comparison")
    print("=" * 80)
    print()

    # Load document
    document = loader.load_document(sample_file)

    if not document:
        print("❌ Failed to load document")
        return

    print(f"📄 Document: {sample_file.name}")
    print(f"   ID: {document.doc_id}")
    print(f"   Total tokens: {fixed_chunker._count_tokens(document.content)}")
    print(f"   Content length: {len(document.content)} characters")
    print()

    # Generate chunks
    fixed_chunks = fixed_chunker.chunk(document)
    semantic_chunks = semantic_chunker.chunk(document)

    # Display comparison
    print("=" * 80)
    print("📊 Comparison Results")
    print("=" * 80)
    print()

    print(f"{'Strategy':<20} {'Chunks':<10} {'Avg Tokens':<15} {'Min Tokens':<15} {'Max Tokens':<15}")
    print("-" * 80)

    fixed_avg = sum(c.token_count for c in fixed_chunks) / len(fixed_chunks) if fixed_chunks else 0
    fixed_min = min((c.token_count for c in fixed_chunks), default=0)
    fixed_max = max((c.token_count for c in fixed_chunks), default=0)

    semantic_avg = sum(c.token_count for c in semantic_chunks) / len(semantic_chunks) if semantic_chunks else 0
    semantic_min = min((c.token_count for c in semantic_chunks), default=0)
    semantic_max = max((c.token_count for c in semantic_chunks), default=0)

    print(
        f"{'Fixed-Size':<20} {len(fixed_chunks):<10} {fixed_avg:<15.1f} {fixed_min:<15} {fixed_max:<15}"
    )
    print(
        f"{'Semantic':<20} {len(semantic_chunks):<10} {semantic_avg:<15.1f} {semantic_min:<15} {semantic_max:<15}"
    )
    print()

    # Display detailed example chunks
    print("=" * 80)
    print("📝 Fixed-Size Chunker - Detailed Examples")
    print("=" * 80)
    for i, chunk in enumerate(fixed_chunks[:3], 1):
        print(f"\n--- Chunk {i} ---")
        print(f"   Index: {chunk.chunk_index}")
        print(f"   Tokens: {chunk.token_count}")
        print(f"   Parent Doc ID: {chunk.parent_doc_id}")
        print(f"   Content (first 400 chars):")
        print("   " + "-" * 76)
        preview = chunk.content[:400]
        if len(chunk.content) > 400:
            preview += "..."
        for line in preview.split("\n"):
            print(f"   {line}")
        print("   " + "-" * 76)
    print()

    print("=" * 80)
    print("📝 Semantic Chunker - Detailed Examples")
    print("=" * 80)
    for i, chunk in enumerate(semantic_chunks[:3], 1):
        print(f"\n--- Chunk {i} ---")
        print(f"   Index: {chunk.chunk_index}")
        print(f"   Tokens: {chunk.token_count}")
        print(f"   Parent Doc ID: {chunk.parent_doc_id}")
        print(f"   Content (first 400 chars):")
        print("   " + "-" * 76)
        preview = chunk.content[:400]
        if len(chunk.content) > 400:
            preview += "..."
        for line in preview.split("\n"):
            print(f"   {line}")
        print("   " + "-" * 76)
    print()

    # Show chunk boundaries comparison
    if len(fixed_chunks) > 1 and len(semantic_chunks) > 1:
        print("=" * 80)
        print("🔍 Chunk Boundary Analysis")
        print("=" * 80)
        print()

        # Show where fixed-size chunks split
        print("Fixed-Size Chunker boundaries:")
        for i, chunk in enumerate(fixed_chunks[:2], 1):
            last_words = chunk.content.split()[-10:]  # Last 10 words
            print(f"   Chunk {i} ends with: ...{' '.join(last_words)}")
        print()

        # Show where semantic chunks split
        print("Semantic Chunker boundaries:")
        for i, chunk in enumerate(semantic_chunks[:2], 1):
            last_words = chunk.content.split()[-10:]  # Last 10 words
            print(f"   Chunk {i} ends with: ...{' '.join(last_words)}")
        print()

    # Use comparison function
    comparison = compare_chunking_strategies(document, fixed_chunker, semantic_chunker)
    
    print("=" * 80)
    print("✅ Comparison complete!")
    print("=" * 80)
    print()
    print("💡 Key Observations:")
    print(f"   - Fixed-Size chunker creates {len(fixed_chunks)} chunks with {128} token overlap")
    print(f"   - Semantic chunker creates {len(semantic_chunks)} chunks preserving sentence boundaries")
    print(f"   - Fixed-Size average: {fixed_avg:.1f} tokens per chunk")
    print(f"   - Semantic average: {semantic_avg:.1f} tokens per chunk")
    print()
    print("   For retrieval, semantic chunking often produces better results because:")
    print("   - Chunks respect sentence boundaries (preserving context)")
    print("   - Less likely to split important information mid-sentence")
    print("   - Better semantic coherence within each chunk")


if __name__ == "__main__":
    test_chunking_comparison_detailed()
