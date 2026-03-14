"""Legacy integration tests for full pipeline."""

import os

import pytest

pytest.skip(
    "Legacy integration test replaced by test_pipeline.py",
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
from rag_system.rag_pipeline import RAGPipeline
from rag_system.reranker import CrossEncoderReranker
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


async def test_rag_pipeline():
    """Test end-to-end RAG pipeline."""
    print("=" * 80)
    print("Testing End-to-End RAG Pipeline")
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
    print("🔧 Initializing pipeline components...")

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
    print("✅ Hybrid retriever initialized")

    # Initialize reranker
    try:
        reranker = CrossEncoderReranker(
            model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
            batch_size=32,
        )
        print("✅ Re-ranker initialized")
    except Exception as e:
        print(f"⚠️  Failed to initialize reranker: {e}")
        reranker = None

    # Initialize LLM client
    try:
        llm_client = LLMClient(api_key=api_key, model_name="gemini-2.0-flash")
        print("✅ LLM client initialized")
    except Exception as e:
        print(f"❌ Failed to initialize LLM client: {e}")
        return

    # Initialize RAG pipeline
    try:
        pipeline = RAGPipeline(
            embedding_manager=embedding_manager,
            vector_store=vector_store,
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
            llm_client=llm_client,
            retrieval_top_k=20,
            rerank_top_k=5,
            enable_reranking=True if reranker else False,
        )
        print("✅ RAG pipeline initialized")
    except Exception as e:
        print(f"❌ Failed to initialize RAG pipeline: {e}")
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
        "What are the key advantages of modern RAG systems?",
    ]

    print("=" * 80)
    print("🔍 Testing End-to-End RAG Pipeline")
    print("=" * 80)
    print()

    for query in test_queries:
        print(f"\n{'='*80}")
        print(f"Query: {query}")
        print(f"{'='*80}")
        print()

        try:
            # Run pipeline
            response = await pipeline.answer_query(query)

            # Display results
            print("📝 Answer:")
            print("-" * 80)
            print(response.answer)
            print("-" * 80)
            print()

            print("📊 Response Metrics:")
            print(f"   Confidence Score: {response.confidence_score:.3f}")
            print(f"   Total Time: {response.total_time:.3f}s")
            print(f"   Retrieval Time: {response.retrieval_time:.3f}s")
            print(f"   Reranking Time: {response.reranking_time:.3f}s")
            print(f"   Generation Time: {response.generation_time:.3f}s")
            print()

            print(f"📚 Sources ({len(response.sources)}):")
            for i, source in enumerate(response.sources[:3], 1):
                print(f"   {i}. [{source['filename']}] Score: {source['score']:.4f}")
                print(f"      {source['content_preview'][:100]}...")
            if len(response.sources) > 3:
                print(f"   ... and {len(response.sources) - 3} more sources")
            print()

        except Exception as e:
            print(f"❌ Error processing query: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Show pipeline statistics
    print("=" * 80)
    print("📊 Pipeline Statistics")
    print("=" * 80)
    print()

    stats = pipeline.get_pipeline_stats()
    print(f"   Total queries: {stats['total_queries']}")
    print(f"   Successful queries: {stats['successful_queries']}")
    print(f"   Failed queries: {stats['failed_queries']}")
    print(f"   Success rate: {stats['success_rate']:.1%}")
    print()
    print(f"   Average retrieval time: {stats['avg_retrieval_time']:.3f}s")
    print(f"   Average reranking time: {stats['avg_reranking_time']:.3f}s")
    print(f"   Average generation time: {stats['avg_generation_time']:.3f}s")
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
    print("✅ Pipeline testing complete!")
    print("=" * 80)
    print()
    print("💡 Pipeline Flow:")
    print("   1. Query → Optimization")
    print("   2. Optimization → Hybrid Retrieval (BM25 + Vector)")
    print("   3. Retrieval → Reranking (Cross-Encoder)")
    print("   4. Reranking → LLM Generation")
    print("   5. Generation → Response (with sources and metrics)")


if __name__ == "__main__":
    asyncio.run(test_rag_pipeline())
