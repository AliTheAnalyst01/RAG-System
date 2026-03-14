"""Legacy integration tests for reranker."""

import os

import pytest

pytest.skip(
    "Legacy integration test relies on external model",
    allow_module_level=not os.getenv("RUN_INTEGRATION"),
)

import asyncio
import logging
import time
from pathlib import Path

from rag_system.chunking import SemanticChunker
from rag_system.document_loader import DocumentLoader
from rag_system.embedding_manager import EmbeddingManager
from rag_system.reranker import CrossEncoderReranker, compare_reranking_results
from rag_system.retrieval import BM25Retriever, HybridRetriever, VectorRetriever
from rag_system.vector_store import WeaviateStore

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Path to test documents
TEST_DOCS_DIR = Path(__file__).parent / "test_documents"


async def test_reranker():
    """Test re-ranking system with comparison metrics."""
    print("=" * 80)
    print("Testing Re-ranking System")
    print("=" * 80)
    print()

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

    # Initialize components
    print("🔧 Initializing components...")

    # Initialize embedding manager
    try:
        embedding_manager = EmbeddingManager(model_name="all-MiniLM-L6-v2", batch_size=32)
        print("✅ Embedding manager initialized")
    except Exception as e:
        print(f"❌ Failed to initialize embedding manager: {e}")
        return

    # Initialize vector store
    try:
        vector_store = WeaviateStore(collection_name="DocumentChunk")
        if not vector_store.client.collections.exists("DocumentChunk"):
            vector_store.create_schema()
        print("✅ Vector store initialized")
    except Exception as e:
        print(f"❌ Failed to initialize vector store: {e}")
        print("   Make sure Weaviate is running: docker run -p 8080:8080 weaviate/weaviate")
        return

    # Initialize retrievers
    bm25_retriever = BM25Retriever()
    vector_retriever = VectorRetriever(vector_store, embedding_manager)
    hybrid_retriever = HybridRetriever(
        bm25_retriever=bm25_retriever,
        vector_retriever=vector_retriever,
        bm25_weight=0.3,
        vector_weight=0.7,
    )
    print("✅ Retrievers initialized")

    # Initialize reranker
    try:
        reranker = CrossEncoderReranker(
            model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
            batch_size=32,
        )
        print("✅ Re-ranker initialized")
    except Exception as e:
        print(f"❌ Failed to initialize reranker: {e}")
        return

    print()

    # Index documents
    print("=" * 80)
    print("📚 Indexing Documents")
    print("=" * 80)
    print()

    try:
        await hybrid_retriever.index_documents(chunks)
        print("✅ Successfully indexed documents")
        print()
    except Exception as e:
        print(f"❌ Failed to index documents: {e}")
        import traceback
        traceback.print_exc()
        return

    # Test queries
    test_queries = [
        "What is retrieval-augmented generation?",
        "How does chunking work?",
        "vector database embeddings",
    ]

    print("=" * 80)
    print("🔍 Testing Re-ranking")
    print("=" * 80)
    print()

    for query in test_queries:
        print(f"\n{'='*80}")
        print(f"Query: {query}")
        print(f"{'='*80}")
        print()

        # Get retrieval results
        print("📊 Retrieval Results (before reranking):")
        try:
            retrieval_results = await hybrid_retriever.retrieve(query, top_k=10)
            print(f"   Retrieved {len(retrieval_results)} results")
            for i, result in enumerate(retrieval_results[:5], 1):
                print(f"   {i}. Score: {result.score:.4f} | Content: {result.chunk.content[:80]}...")
        except Exception as e:
            print(f"   ❌ Error: {e}")
            continue

        print()

        # Re-rank results
        print("🔄 Re-ranking Results:")
        try:
            rerank_start_time = time.time()
            reranked_results = reranker.rerank(query, retrieval_results, top_k=5)
            rerank_latency = time.time() - rerank_start_time

            print(f"   Re-ranked {len(retrieval_results)} chunks to top {len(reranked_results)}")
            print(f"   Latency: {rerank_latency:.4f} seconds")
            print()
            print(f"   Top {len(reranked_results)} reranked results:")
            for i, result in enumerate(reranked_results, 1):
                print(f"   {i}. Rerank Score: {result.score:.4f} | Content: {result.chunk.content[:80]}...")
        except Exception as e:
            print(f"   ❌ Error: {e}")
            import traceback
            traceback.print_exc()
            continue

        print()

        # Compare results
        print("📈 Comparison Metrics:")
        try:
            comparison = compare_reranking_results(retrieval_results, reranked_results)

            print(f"   Original results: {comparison['original_results_count']}")
            print(f"   Reranked results: {comparison['reranked_results_count']}")
            print()

            # Score distribution
            print("   Score Distribution:")
            orig_dist = comparison["score_distribution"]["original"]
            rerank_dist = comparison["score_distribution"]["reranked"]
            print(f"     Original  - Mean: {orig_dist['mean']:.4f}, Min: {orig_dist['min']:.4f}, Max: {orig_dist['max']:.4f}")
            print(f"     Reranked  - Mean: {rerank_dist['mean']:.4f}, Min: {rerank_dist['min']:.4f}, Max: {rerank_dist['max']:.4f}")
            print()

            # Position changes
            print("   Position Changes:")
            position_changes = comparison["position_changes"]
            for change in position_changes[:5]:
                if change["original_position"] is not None:
                    change_str = f"{change['change']:+d}" if change["change"] != 0 else "0"
                    print(
                        f"     Chunk {change['chunk_id']}: "
                        f"{change['original_position']} → {change['new_position']} "
                        f"({change_str})"
                    )
            print()

            # Top-k overlap
            overlap = comparison["top_k_overlap"]
            print(f"   Top-{overlap['k']} Overlap: {overlap['overlap']}/{overlap['k']} ({overlap['overlap_rate']:.1%})")
            print()

        except Exception as e:
            print(f"   ❌ Error comparing results: {e}")
            import traceback
            traceback.print_exc()

    # Show reranker metrics
    print("=" * 80)
    print("📊 Re-ranker Metrics")
    print("=" * 80)
    print()

    metrics = reranker.get_metrics()
    print(f"   Total reranks: {metrics['total_reranks']}")
    print(f"   Cache hits: {metrics['cache_hits']}")
    print(f"   Cache misses: {metrics['cache_misses']}")
    print(f"   Cache hit rate: {metrics['cache_hit_rate']:.2%}")
    print(f"   Total latency: {metrics['total_latency']:.4f} seconds")
    print(f"   Average latency: {metrics['avg_latency']:.4f} seconds")
    print(f"   Batch scores computed: {metrics['batch_scores']}")
    print(f"   Cache enabled: {metrics['cache_enabled']}")
    print()

    # Cleanup
    print("=" * 80)
    print("🧹 Cleanup")
    print("=" * 80)
    print()

    try:
        vector_store.close()
        print("✅ Closed vector store connection")
    except Exception as e:
        print(f"⚠️  Error closing vector store: {e}")

    print()
    print("=" * 80)
    print("✅ Testing complete!")
    print("=" * 80)
    print()
    print("💡 Observations:")
    print("   - Re-ranking typically improves precision for top-k results")
    print("   - Cross-encoder models are slower but more accurate than bi-encoders")
    print("   - Position changes show how reranking affects result ordering")
    print("   - Caching helps reduce latency for repeated query-chunk pairs")


if __name__ == "__main__":
    asyncio.run(test_reranker())
