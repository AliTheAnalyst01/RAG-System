"""Legacy integration tests for embedding manager."""

import os

import pytest

pytest.skip(
    "Legacy integration test replaced by test_embeddings.py",
    allow_module_level=not os.getenv("RUN_INTEGRATION"),
)

import asyncio
import time
from pathlib import Path

from rag_system.chunking import SemanticChunker
from rag_system.document_loader import DocumentLoader
from rag_system.embedding_manager import EmbeddingManager

# Try to import Redis for testing
try:
    from redis import Redis

    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    print("⚠️  Redis not available, testing without cache")

# Path to test documents
TEST_DOCS_DIR = Path(__file__).parent / "test_documents"


async def test_embedding_manager():
    """Test embedding manager with chunking and caching."""
    print("=" * 80)
    print("Testing Embedding Manager with Caching")
    print("=" * 80)
    print()

    # Initialize Redis client (optional)
    redis_client = None
    if REDIS_AVAILABLE:
        try:
            redis_url = "redis://localhost:6379/0"
            redis_client = Redis.from_url(redis_url, decode_responses=False)
            redis_client.ping()
            print(f"✅ Connected to Redis at {redis_url}")
            print()

            # Clear cache for clean test
            cache_keys = redis_client.keys("embedding:*")
            if cache_keys:
                redis_client.delete(*cache_keys)
                print(f"🧹 Cleared {len(cache_keys)} cache entries")
                print()
        except Exception as e:
            print(f"⚠️  Redis connection failed: {e}")
            print("   Continuing without cache...")
            print()
            redis_client = None
    else:
        print("⚠️  Redis not available - testing without caching")
        print()

    # Initialize embedding manager
    print("🔧 Initializing Embedding Manager...")
    try:
        manager = EmbeddingManager(
            redis_client=redis_client,
            model_name="all-MiniLM-L6-v2",
            batch_size=32,
        )
        print(f"✅ Loaded model: {manager.model_name}")
        print(f"   Batch size: {manager.batch_size}")
        print(f"   Cache enabled: {manager.redis_client is not None}")
        print()
    except Exception as e:
        print(f"❌ Failed to initialize embedding manager: {e}")
        return

    # Load and chunk a document
    print("📄 Loading and chunking document...")
    loader = DocumentLoader()
    chunker = SemanticChunker(min_chunk_size=256, max_chunk_size=512)

    sample_file = TEST_DOCS_DIR / "long_sample.txt"
    if not sample_file.exists():
        sample_file = TEST_DOCS_DIR / "sample.md"

    if not sample_file.exists():
        print(f"❌ Test document not found")
        return

    document = loader.load_document(sample_file)
    if not document:
        print(f"❌ Failed to load document")
        return

    chunks = chunker.chunk(document)
    print(f"✅ Loaded document: {sample_file.name}")
    print(f"   Created {len(chunks)} chunks")
    print()

    # Test single embedding
    if chunks:
        print("=" * 80)
        print("🧪 Test 1: Single Embedding (with caching)")
        print("=" * 80)

        test_text = chunks[0].content
        print(f"   Text length: {len(test_text)} characters")
        print(f"   Text preview: {test_text[:100]}...")
        print()

        # First run (should miss cache)
        print("   📊 First run (cache miss expected)...")
        start_time = time.time()
        embedding1 = await manager.embed_text(test_text)
        first_run_time = time.time() - start_time
        print(f"   ✅ Generated embedding in {first_run_time:.4f} seconds")
        print(f"   Embedding dimension: {len(embedding1)}")
        print()

        # Second run (should hit cache)
        print("   📊 Second run (cache hit expected)...")
        start_time = time.time()
        embedding2 = await manager.embed_text(test_text)
        second_run_time = time.time() - start_time
        print(f"   ✅ Retrieved embedding in {second_run_time:.4f} seconds")
        print(f"   Embedding dimension: {len(embedding2)}")
        print()

        # Verify embeddings are the same
        if embedding1 == embedding2:
            print("   ✅ Embeddings match (caching working correctly)")
        else:
            print("   ⚠️  Embeddings differ (cache may not be working)")

        # Calculate speedup
        if second_run_time > 0:
            speedup = first_run_time / second_run_time
            print(f"   ⚡ Speedup: {speedup:.2f}x faster with cache")
        print()

    # Test batch embedding
    print("=" * 80)
    print("🧪 Test 2: Batch Embedding (with caching)")
    print("=" * 80)

    # Use first 5 chunks for testing
    test_chunks = chunks[:5]
    texts = [chunk.content for chunk in test_chunks]

    print(f"   Number of texts: {len(texts)}")
    print(f"   Total text length: {sum(len(t) for t in texts)} characters")
    print()

    # First run (should miss cache for all)
    print("   📊 First batch run (cache miss expected for all)...")
    start_time = time.time()
    embeddings1 = await manager.embed_batch(texts)
    first_batch_time = time.time() - start_time
    print(f"   ✅ Generated {len(embeddings1)} embeddings in {first_batch_time:.4f} seconds")
    print(f"   Average time per embedding: {first_batch_time / len(embeddings1):.4f} seconds")
    print()

    # Second run (should hit cache for all)
    print("   📊 Second batch run (cache hit expected for all)...")
    start_time = time.time()
    embeddings2 = await manager.embed_batch(texts)
    second_batch_time = time.time() - start_time
    print(f"   ✅ Retrieved {len(embeddings2)} embeddings in {second_batch_time:.4f} seconds")
    print(f"   Average time per embedding: {second_batch_time / len(embeddings2):.4f} seconds")
    print()

    # Calculate speedup
    if second_batch_time > 0:
        batch_speedup = first_batch_time / second_batch_time
        print(f"   ⚡ Batch speedup: {batch_speedup:.2f}x faster with cache")
    print()

    # Display cache statistics
    print("=" * 80)
    print("📊 Cache Statistics")
    print("=" * 80)

    stats = manager.get_cache_stats()
    print(f"   Total requests: {stats['total_requests']}")
    print(f"   Cache hits: {stats['cache_hits']}")
    print(f"   Cache misses: {stats['cache_misses']}")
    print(f"   Hit rate: {stats['hit_rate']:.2%}")
    print(f"   Cost saved (estimated): ${stats['cost_saved']:.6f}")
    print(f"   Cache enabled: {stats['cache_enabled']}")
    print()

    # Verify Redis cache
    if redis_client:
        print("=" * 80)
        print("🔍 Redis Cache Verification")
        print("=" * 80)

        cache_keys = redis_client.keys("embedding:*")
        print(f"   Cached embeddings in Redis: {len(cache_keys)}")
        print(f"   Expected: {len(test_chunks) + 1} (1 single + {len(test_chunks)} batch)")

        # Show sample cache keys
        if cache_keys:
            print(f"\n   Sample cache keys (first 3):")
            for key in cache_keys[:3]:
                key_str = key.decode("utf-8") if isinstance(key, bytes) else key
                print(f"     - {key_str}")
        print()

    print("=" * 80)
    print("✅ Testing complete!")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(test_embedding_manager())
