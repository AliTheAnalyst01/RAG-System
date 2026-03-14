"""Tests for evaluator metrics and reporting."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_system.evaluator import EvaluationConfig, Evaluator
from rag_system.models import Chunk, ScoredChunk


class FakeHybridRetriever:
    async def retrieve(self, _query: str, top_k: int = 20):
        chunks = [
            Chunk(
                content="alpha beta",
                parent_doc_id="doc-1",
                chunk_index=0,
                token_count=2,
                metadata={"filename": "a.txt"},
                chunk_id="c1",
            ),
            Chunk(
                content="gamma delta",
                parent_doc_id="doc-2",
                chunk_index=0,
                token_count=2,
                metadata={"filename": "b.txt"},
                chunk_id="c2",
            ),
        ]
        return [
            ScoredChunk(chunk=chunks[0], score=0.9, rank=1),
            ScoredChunk(chunk=chunks[1], score=0.8, rank=2),
        ][:top_k]


class FakePipeline:
    def __init__(self):
        self.hybrid_retriever = FakeHybridRetriever()
        self.llm_client = None

    async def answer_query(self, query: str):
        return None


@pytest.mark.asyncio
async def test_run_evaluation_writes_outputs(tmp_path: Path):
    pipeline = FakePipeline()
    config = EvaluationConfig(include_generation=False, output_dir=tmp_path)
    evaluator = Evaluator(pipeline, config=config)

    test_queries = [
        {
            "query": "alpha",
            "expected_answer_contains": ["alpha"],
            "relevant_doc_ids": ["doc-1"],
            "difficulty_level": "easy",
        },
        {
            "query": "gamma",
            "expected_answer_contains": ["gamma"],
            "relevant_doc_ids": ["doc-2"],
            "difficulty_level": "easy",
        },
    ]

    results = await evaluator.run_evaluation(test_queries)
    assert results["summary"]["total_queries"] == 2
    assert results["retrieval_metrics"]["precision@5"] > 0

    json_path = tmp_path / f"evaluation_results_{results['run_id']}.json"
    md_path = tmp_path / f"evaluation_report_{results['run_id']}.md"
    assert json_path.exists()
    assert md_path.exists()


class FakeLLMClient:
    def get_cost_stats(self):
        return {
            "average_cost_per_request": 0.001,
            "total_requests": 1,
            "model_name": "fake-model",
        }


class FakePipelineWithAnswers(FakePipeline):
    def __init__(self):
        super().__init__()
        self.llm_client = FakeLLMClient()

    async def answer_query(self, query: str):
        from rag_system.models import RAGResponse

        return RAGResponse(
            answer="Answer with [Source 1]",
            sources=[{"content_preview": "alpha beta", "chunk_id": "c1"}],
            confidence_score=0.9,
            retrieval_time=0.01,
            reranking_time=0.0,
            generation_time=0.02,
            total_time=0.03,
            metadata={"query": query},
        )


@pytest.mark.asyncio
async def test_run_evaluation_with_generation(tmp_path: Path):
    pipeline = FakePipelineWithAnswers()
    config = EvaluationConfig(include_generation=True, output_dir=tmp_path)
    evaluator = Evaluator(pipeline, config=config)

    test_queries = [
        {
            "query": "alpha",
            "expected_answer_contains": ["alpha"],
            "relevant_doc_ids": ["doc-1"],
            "difficulty_level": "easy",
        }
    ]
    results = await evaluator.run_evaluation(test_queries)
    assert results["answer_metrics"]["exact_match"] >= 0.0
    assert results["hallucination_metrics"]["missing_sources"] == 0.0
