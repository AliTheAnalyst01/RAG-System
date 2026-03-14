"""Run precision optimization experiments on the synthetic test set."""

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rag_system.chunking import FixedSizeChunker
from rag_system.document_loader import DocumentLoader
from rag_system.embedding_manager import EmbeddingManager
from rag_system.evaluator import load_test_queries
from rag_system.reranker import CrossEncoderReranker
from rag_system.retrieval import BM25Retriever, HybridRetriever, VectorRetriever
from rag_system.vector_store import WeaviateStore


DATA_DIR = Path("/home/faizan/Development/Rag_system_task")
TEST_DOCS = DATA_DIR / "tests" / "test_documents"
TEST_QUERIES = DATA_DIR / "data" / "evaluation" / "test_queries.json"


@dataclass
class ExperimentConfig:
    name: str
    bm25_weight: float
    vector_weight: float
    retrieval_top_k: int
    rerank_top_k: Optional[int] = None
    score_threshold: Optional[float] = None


def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    if not retrieved:
        return 0.0 if relevant else 0.0
    top_k = retrieved[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / min(k, len(top_k)) if top_k else 0.0


def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    if not relevant:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(relevant)


def mrr(retrieved: List[str], relevant: List[str]) -> float:
    if not relevant:
        return 0.0
    for idx, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / idx
    return 0.0


async def build_index(
    chunk_size: int, overlap: int
) -> Tuple[HybridRetriever, WeaviateStore]:
    loader = DocumentLoader()
    documents = loader.load_directory(TEST_DOCS, recursive=False)
    for doc in documents:
        filename = doc.metadata.get("filename", "unknown")
        doc.doc_id = f"test_docs/{filename}"

    chunker = FixedSizeChunker(chunk_size=chunk_size, overlap=overlap)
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
    return hybrid, vector_store


def dedupe_doc_ids(doc_ids: List[str]) -> List[str]:
    seen = set()
    ordered = []
    for doc_id in doc_ids:
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            ordered.append(doc_id)
    return ordered


async def run_experiment(
    hybrid: HybridRetriever,
    queries: List[Dict[str, object]],
    config: ExperimentConfig,
    reranker: Optional[CrossEncoderReranker] = None,
) -> Dict[str, float]:
    precision_vals = []
    recall_vals = []
    mrr_vals = []

    for entry in queries:
        query_text = str(entry.get("query", ""))
        relevant = [str(doc_id) for doc_id in entry.get("relevant_doc_ids", [])]

        hybrid.bm25_weight = config.bm25_weight
        hybrid.vector_weight = config.vector_weight

        results = await hybrid.retrieve(query_text, top_k=config.retrieval_top_k)
        if config.score_threshold is not None:
            results = [result for result in results if result.score >= config.score_threshold]

        if reranker and config.rerank_top_k:
            reranked = reranker.rerank(query_text, results, top_k=config.rerank_top_k)
            results = reranked

        retrieved_ids = dedupe_doc_ids([result.chunk.parent_doc_id for result in results])
        precision_vals.append(precision_at_k(retrieved_ids, relevant, 5))
        recall_vals.append(recall_at_k(retrieved_ids, relevant, 5))
        mrr_vals.append(mrr(retrieved_ids, relevant))

    return {
        "precision@5": sum(precision_vals) / len(precision_vals),
        "recall@5": sum(recall_vals) / len(recall_vals),
        "mrr": sum(mrr_vals) / len(mrr_vals),
    }


async def main() -> None:
    queries = load_test_queries(TEST_QUERIES)
    reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")

    print("== Chunk size 256, overlap 64 ==")
    hybrid, vector_store = await build_index(chunk_size=256, overlap=64)

    experiments = [
        ExperimentConfig(
            name="alpha=0.7 (bm25=0.7, vector=0.3)",
            bm25_weight=0.7,
            vector_weight=0.3,
            retrieval_top_k=10,
        ),
        ExperimentConfig(
            name="alpha=0.3 (bm25=0.3, vector=0.7)",
            bm25_weight=0.3,
            vector_weight=0.7,
            retrieval_top_k=10,
        ),
        ExperimentConfig(
            name="rerank top-10 -> top-5 (bm25=0.3, vector=0.7)",
            bm25_weight=0.3,
            vector_weight=0.7,
            retrieval_top_k=10,
            rerank_top_k=5,
        ),
        ExperimentConfig(
            name="retrieve top-3 only (bm25=0.3, vector=0.7)",
            bm25_weight=0.3,
            vector_weight=0.7,
            retrieval_top_k=3,
        ),
        ExperimentConfig(
            name="score threshold 0.02 (bm25=0.3, vector=0.7)",
            bm25_weight=0.3,
            vector_weight=0.7,
            retrieval_top_k=10,
            score_threshold=0.02,
        ),
    ]

    for config in experiments:
        use_reranker = reranker if config.rerank_top_k else None
        metrics = await run_experiment(hybrid, queries, config, reranker=use_reranker)
        print(f"{config.name}: {metrics}")

    print("")
    print("== Chunk size 512, overlap 50 ==")
    vector_store.close()
    hybrid_large, vector_store_large = await build_index(chunk_size=512, overlap=50)
    config = ExperimentConfig(
        name="chunk_size=512 overlap=50 (bm25=0.3, vector=0.7)",
        bm25_weight=0.3,
        vector_weight=0.7,
        retrieval_top_k=10,
    )
    metrics = await run_experiment(hybrid_large, queries, config)
    print(f"{config.name}: {metrics}")
    vector_store_large.close()


if __name__ == "__main__":
    asyncio.run(main())
