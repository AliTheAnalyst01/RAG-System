"""Verify that test queries align with indexed corpus."""

import asyncio
from pathlib import Path

from rag_system.chunking import FixedSizeChunker
from rag_system.document_loader import DocumentLoader
from rag_system.embedding_manager import EmbeddingManager
from rag_system.evaluator import load_test_queries
from rag_system.retrieval import BM25Retriever, HybridRetriever, VectorRetriever
from rag_system.vector_store import WeaviateStore


DATA_DIR = Path("/home/faizan/Development/Rag_system_task")
TEST_DOCS = DATA_DIR / "tests" / "test_documents"
TEST_QUERIES = DATA_DIR / "data" / "evaluation" / "test_queries.json"


async def main() -> None:
    loader = DocumentLoader()
    documents = loader.load_directory(TEST_DOCS, recursive=False)
    for doc in documents:
        filename = doc.metadata.get("filename", "unknown")
        doc.doc_id = f"test_docs/{filename}"

    chunker = FixedSizeChunker(chunk_size=256, overlap=64)
    chunks = []
    for doc in documents:
        chunks.extend(chunker.chunk(doc))

    embedding_manager = EmbeddingManager(model_name="all-MiniLM-L6-v2", batch_size=16)
    vector_store = WeaviateStore(collection_name="EvaluationChunk")
    if vector_store.client.collections.exists("EvaluationChunk"):
        vector_store.delete_collection()
    vector_store.create_schema()

    bm25 = BM25Retriever()
    vector = VectorRetriever(vector_store, embedding_manager)
    hybrid = HybridRetriever(bm25, vector, bm25_weight=0.3, vector_weight=0.7)
    await hybrid.index_documents(chunks)

    indexed_doc_ids = {chunk.parent_doc_id for chunk in chunks}
    test_queries = load_test_queries(TEST_QUERIES)

    print(f"Indexed doc IDs: {sorted(indexed_doc_ids)}")
    print("")

    for entry in test_queries:
        query_text = entry.get("query", "")
        expected_ids = set(entry.get("relevant_doc_ids", []))
        missing = expected_ids - indexed_doc_ids
        if missing:
            print(f"Query: {query_text[:60]}...")
            print(f"  Missing expected doc IDs: {sorted(missing)}")
            continue

        results = await hybrid.retrieve(query_text, top_k=20)
        found_ids = {result.chunk.parent_doc_id for result in results}
        overlap = expected_ids & found_ids
        print(f"Query: {query_text[:60]}...")
        print(f"  Expected {len(expected_ids)} docs, found {len(overlap)} in top-20")
        if not overlap:
            print("  ⚠️  ZERO OVERLAP - ground truth not in top-20")
        print("")


if __name__ == "__main__":
    asyncio.run(main())
