"""Legacy integration tests for LLM client."""

import os

import pytest

pytest.skip(
    "Legacy integration test relies on external LLM",
    allow_module_level=not os.getenv("RUN_INTEGRATION"),
)

import asyncio
import logging
import os
from pathlib import Path

from rag_system.chunking import SemanticChunker
from rag_system.document_loader import DocumentLoader
from rag_system.embedding_manager import EmbeddingManager
from rag_system.llm_client import LLMClient
from rag_system.retrieval import HybridRetriever, VectorRetriever, BM25Retriever
from rag_system.vector_store import WeaviateStore

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Path to test documents
TEST_DOCS_DIR = Path(__file__).parent / "test_documents"


async def test_llm_client():
    """Test LLM client with retrieval and source attribution."""
    print("=" * 80)
    print("Testing LLM Client with Gemini API")
    print("=" * 80)
    print()

    # Check for API key
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("❌ GEMINI_API_KEY environment variable not set")
        print("   Set it with: export GEMINI_API_KEY=your_api_key")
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

    # Initialize LLM client
    try:
        llm_client = LLMClient(api_key=api_key, model_name="gemini-2.0-flash")
        print("✅ LLM client initialized")
    except Exception as e:
        print(f"❌ Failed to initialize LLM client: {e}")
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
        "How does chunking work in RAG systems?",
    ]

    print("=" * 80)
    print("🤖 Testing LLM Generation with Source Attribution")
    print("=" * 80)
    print()

    for query in test_queries:
        print(f"\n{'='*80}")
        print(f"Query: {query}")
        print(f"{'='*80}")
        print()

        # Retrieve relevant chunks
        print("📊 Retrieving relevant chunks...")
        try:
            retrieval_results = await hybrid_retriever.retrieve(query, top_k=5)
            print(f"   Retrieved {len(retrieval_results)} chunks")
            for i, result in enumerate(retrieval_results[:3], 1):
                source = result.chunk.metadata.get("filename", "Unknown")
                print(f"   {i}. [{source}] - {result.chunk.content[:80]}...")
        except Exception as e:
            print(f"   ❌ Error: {e}")
            continue

        print()

        # Generate answer
        print("🤖 Generating answer...")
        try:
            answer = await llm_client.generate_answer(query, retrieval_results, stream=False)

            print()
            print("📝 Answer:")
            print("-" * 80)
            print(answer)
            print("-" * 80)
            print()

            # Check for source citations
            has_citations = "[Source" in answer or "[source" in answer or "Source" in answer
            print(f"✅ Source citations present: {has_citations}")
            print()

        except Exception as e:
            print(f"   ❌ Error generating answer: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Show cost statistics
    print("=" * 80)
    print("💰 Cost Statistics")
    print("=" * 80)
    print()

    stats = llm_client.get_cost_stats()
    print(f"   Total requests: {stats['total_requests']}")
    print(f"   Total input tokens: {stats['total_input_tokens']:,}")
    print(f"   Total output tokens: {stats['total_output_tokens']:,}")
    print(f"   Total tokens: {stats['total_tokens']:,}")
    print(f"   Total cost: ${stats['total_cost']:.6f}")
    print(f"   Average cost per request: ${stats['average_cost_per_request']:.6f}")
    print(f"   Failed requests: {stats['failed_requests']}")
    print(f"   Success rate: {stats['success_rate']:.1%}")
    print()

    # Health check
    print("=" * 80)
    print("🏥 Health Check")
    print("=" * 80)
    print()

    try:
        is_healthy = llm_client.health_check()
        print(f"   Service health: {'✅ Healthy' if is_healthy else '❌ Unhealthy'}")
    except Exception as e:
        print(f"   ❌ Health check failed: {e}")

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
    print("   - Check if the answer correctly cites sources")
    print("   - Verify that answers are based on context only")
    print("   - Confirm that hallucination prevention is working")


if __name__ == "__main__":
    asyncio.run(test_llm_client())
