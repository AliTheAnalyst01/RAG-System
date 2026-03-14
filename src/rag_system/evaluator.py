"""Evaluation utilities for RAG system performance and quality."""

from __future__ import annotations

import asyncio
import cProfile
import io
import json
import logging
import math
import os
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .models import RAGResponse, ScoredChunk
from .rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)


@dataclass
class EvaluationConfig:
    """Configuration for evaluation runs."""

    k_values: Tuple[int, ...] = (5, 10)
    retrieval_top_k: Optional[int] = None
    latency_percentiles: Tuple[int, ...] = (50, 95, 99)
    hallucination_overlap_threshold: float = 0.3
    include_generation: bool = True
    output_dir: Path = Path("data/evaluation")
    run_id: Optional[str] = None


@dataclass
class QueryResult:
    """Per-query evaluation result."""

    query: str
    expected_answer_contains: List[str]
    relevant_doc_ids: List[str]
    difficulty_level: str
    retrieved_doc_ids: List[str] = field(default_factory=list)
    answer: str = ""
    sources: List[Dict[str, Any]] = field(default_factory=list)
    latency_seconds: float = 0.0
    retrieval_metrics: Dict[str, Optional[float]] = field(default_factory=dict)
    answer_metrics: Dict[str, Optional[float]] = field(default_factory=dict)
    hallucination_flags: Dict[str, bool] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


def load_test_queries(path: Path) -> List[Dict[str, Any]]:
    """Load test queries JSON from disk."""
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("Test queries JSON must be a list of query objects.")
    return data


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


def _tokenize(text: str) -> List[str]:
    return _normalize_text(text).split()


def _precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> Optional[float]:
    if not retrieved:
        return 0.0 if relevant else None
    top_k = retrieved[:k]
    if not top_k:
        return 0.0 if relevant else None
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / min(k, len(top_k))


def _recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> Optional[float]:
    if not relevant:
        return None
    top_k = retrieved[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(relevant)


def _mrr(retrieved: List[str], relevant: List[str]) -> Optional[float]:
    if not relevant:
        return None
    for idx, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / idx
    return 0.0


def _ndcg_at_k(retrieved: List[str], relevant: List[str], k: int) -> Optional[float]:
    if not relevant:
        return None
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    dcg = 0.0
    for idx, doc_id in enumerate(top_k, start=1):
        rel = 1.0 if doc_id in relevant else 0.0
        dcg += rel / math.log2(idx + 1)
    ideal_rels = [1.0] * min(len(relevant), k)
    idcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def _exact_match(answer: str, expected_fragments: List[str]) -> Optional[float]:
    if not expected_fragments:
        return None
    normalized = _normalize_text(answer)
    return 1.0 if all(fragment.lower() in normalized for fragment in expected_fragments) else 0.0


def _f1_score(answer: str, expected_fragments: List[str]) -> Optional[float]:
    if not expected_fragments:
        return None
    expected_text = " ".join(expected_fragments)
    answer_tokens = _tokenize(answer)
    expected_tokens = _tokenize(expected_text)
    if not answer_tokens or not expected_tokens:
        return 0.0
    overlap = sum(1 for token in answer_tokens if token in expected_tokens)
    precision = overlap / len(answer_tokens)
    recall = overlap / len(expected_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _bleu_score(answer: str, expected_fragments: List[str], max_n: int = 4) -> Optional[float]:
    if not expected_fragments:
        return None
    reference = _tokenize(" ".join(expected_fragments))
    candidate = _tokenize(answer)
    if not reference or not candidate:
        return 0.0
    precisions = []
    for n in range(1, max_n + 1):
        ref_ngrams = {}
        for i in range(len(reference) - n + 1):
            ngram = tuple(reference[i : i + n])
            ref_ngrams[ngram] = ref_ngrams.get(ngram, 0) + 1
        cand_ngrams = {}
        for i in range(len(candidate) - n + 1):
            ngram = tuple(candidate[i : i + n])
            cand_ngrams[ngram] = cand_ngrams.get(ngram, 0) + 1
        overlap = 0
        total = 0
        for ngram, count in cand_ngrams.items():
            total += count
            overlap += min(count, ref_ngrams.get(ngram, 0))
        precisions.append((overlap + 1) / (total + 1))
    geo_mean = math.exp(sum(math.log(p) for p in precisions) / max_n)
    brevity_penalty = 1.0
    if len(candidate) < len(reference):
        brevity_penalty = math.exp(1 - len(reference) / max(len(candidate), 1))
    return geo_mean * brevity_penalty


def _estimate_support_ratio(answer: str, sources: List[Dict[str, Any]]) -> float:
    if not sources or not answer:
        return 0.0
    context = " ".join(source.get("content_preview", "") for source in sources)
    answer_tokens = set(_tokenize(answer))
    if not answer_tokens:
        return 0.0
    context_tokens = set(_tokenize(context))
    if not context_tokens:
        return 0.0
    overlap = sum(1 for token in answer_tokens if token in context_tokens)
    return overlap / max(len(answer_tokens), 1)


def _has_source_citations(answer: str) -> bool:
    normalized = answer.lower()
    return "[source" in normalized or "source" in normalized


def _latency_percentiles(latencies: List[float], percentiles: Iterable[int]) -> Dict[str, float]:
    if not latencies:
        return {f"p{p}": 0.0 for p in percentiles}
    sorted_vals = sorted(latencies)
    results = {}
    for p in percentiles:
        k = (len(sorted_vals) - 1) * (p / 100)
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            value = sorted_vals[int(k)]
        else:
            d0 = sorted_vals[int(f)] * (c - k)
            d1 = sorted_vals[int(c)] * (k - f)
            value = d0 + d1
        results[f"p{p}"] = value
    return results


def _paired_t_test(baseline: List[float], current: List[float]) -> Dict[str, float]:
    if len(baseline) != len(current) or not baseline:
        return {"t_stat": 0.0, "p_value": 1.0}
    diffs = [c - b for b, c in zip(baseline, current)]
    mean_diff = statistics.mean(diffs)
    if len(diffs) < 2:
        return {"t_stat": 0.0, "p_value": 1.0}
    std_diff = statistics.stdev(diffs)
    if std_diff == 0:
        return {"t_stat": 0.0, "p_value": 1.0}
    t_stat = mean_diff / (std_diff / math.sqrt(len(diffs)))
    # Normal approximation for p-value
    p_value = math.erfc(abs(t_stat) / math.sqrt(2))
    return {"t_stat": t_stat, "p_value": p_value}


class Evaluator:
    """Evaluator for RAG system metrics and reporting."""

    def __init__(self, pipeline: RAGPipeline, config: Optional[EvaluationConfig] = None):
        self.pipeline = pipeline
        self.config = config or EvaluationConfig()
        if not self.config.run_id:
            self.config.run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    async def run_evaluation(
        self,
        test_queries: List[Dict[str, Any]],
        baseline_results: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run evaluation over provided test queries."""
        logger.info("Starting evaluation run")
        run_start = time.perf_counter()
        profile = cProfile.Profile()
        profile.enable()

        query_results: List[QueryResult] = []
        answer_latencies: List[float] = []
        precision_at_5: List[float] = []
        precision_at_10: List[float] = []

        for entry in test_queries:
            result = await self._evaluate_single_query(entry)
            query_results.append(result)
            if result.latency_seconds:
                answer_latencies.append(result.latency_seconds)
            if result.retrieval_metrics.get("precision@5") is not None:
                precision_at_5.append(result.retrieval_metrics["precision@5"])
            if result.retrieval_metrics.get("precision@10") is not None:
                precision_at_10.append(result.retrieval_metrics["precision@10"])

        profile.disable()
        profile_path = self.output_dir / f"profile_{self.config.run_id}.txt"
        with profile_path.open("w", encoding="utf-8") as handle:
            stats = pstats_stats(profile)
            handle.write(stats)

        run_end = time.perf_counter()
        total_time = run_end - run_start
        throughput = len(test_queries) / total_time if total_time > 0 else 0.0

        latency_stats = _latency_percentiles(answer_latencies, self.config.latency_percentiles)
        retrieval_stats = self._aggregate_retrieval_metrics(query_results)
        answer_stats = self._aggregate_answer_metrics(query_results)
        hallucination_stats = self._aggregate_hallucination_metrics(query_results)
        cost_stats = self._collect_cost_stats()

        results = {
            "run_id": self.config.run_id,
            "timestamp": datetime.utcnow().isoformat(),
            "per_query": {
                "precision@5": precision_at_5,
                "precision@10": precision_at_10,
                "latency": answer_latencies,
            },
            "summary": {
                "total_queries": len(test_queries),
                "throughput_qps": throughput,
                "avg_latency_seconds": statistics.mean(answer_latencies) if answer_latencies else 0.0,
                "latency_percentiles": latency_stats,
            },
            "retrieval_metrics": retrieval_stats,
            "answer_metrics": answer_stats,
            "hallucination_metrics": hallucination_stats,
            "cost_metrics": cost_stats,
            "query_results": [result.__dict__ for result in query_results],
            "profiling": {
                "profile_path": str(profile_path),
                "top_functions": stats_top_functions(stats),
            },
            "baseline_comparison": self._compare_with_baseline(
                baseline_results, precision_at_5, answer_latencies
            ),
        }

        self._export_results(results)
        self._generate_visualizations(query_results)
        self._export_markdown_report(results)
        return results

    async def _evaluate_single_query(self, entry: Dict[str, Any]) -> QueryResult:
        query = entry.get("query", "")
        expected_fragments = entry.get("expected_answer_contains", [])
        relevant_doc_ids = entry.get("relevant_doc_ids", [])
        difficulty = entry.get("difficulty_level", "unknown")
        result = QueryResult(
            query=query,
            expected_answer_contains=expected_fragments,
            relevant_doc_ids=relevant_doc_ids,
            difficulty_level=difficulty,
        )

        start_time = time.perf_counter()
        try:
            retrieved = await self._retrieve_documents(query)
            result.retrieved_doc_ids = retrieved
            result.retrieval_metrics = self._compute_retrieval_metrics(
                retrieved, relevant_doc_ids
            )

            if self.config.include_generation:
                response = await self.pipeline.answer_query(query)
                result.answer = response.answer
                result.sources = response.sources
                result.answer_metrics = self._compute_answer_metrics(response, expected_fragments)
                result.hallucination_flags = self._detect_hallucinations(response)

        except Exception as exc:
            result.errors.append(str(exc))

        result.latency_seconds = time.perf_counter() - start_time
        return result

    async def _retrieve_documents(self, query: str) -> List[str]:
        if not self.pipeline.hybrid_retriever:
            raise ValueError("Hybrid retriever is not initialized.")
        top_k = self.config.retrieval_top_k or max(self.config.k_values)
        results = await self.pipeline.hybrid_retriever.retrieve(query, top_k=top_k)
        seen = set()
        ordered_doc_ids = []
        for result in results:
            doc_id = result.chunk.parent_doc_id
            if not doc_id or doc_id in seen:
                continue
            seen.add(doc_id)
            ordered_doc_ids.append(doc_id)
        return ordered_doc_ids

    def _compute_retrieval_metrics(
        self, retrieved: List[str], relevant: List[str]
    ) -> Dict[str, Optional[float]]:
        metrics = {}
        for k in self.config.k_values:
            metrics[f"precision@{k}"] = _precision_at_k(retrieved, relevant, k)
            metrics[f"recall@{k}"] = _recall_at_k(retrieved, relevant, k)
            metrics[f"ndcg@{k}"] = _ndcg_at_k(retrieved, relevant, k)
        metrics["mrr"] = _mrr(retrieved, relevant)
        return metrics

    def _compute_answer_metrics(
        self, response: RAGResponse, expected_fragments: List[str]
    ) -> Dict[str, Optional[float]]:
        answer = response.answer
        return {
            "exact_match": _exact_match(answer, expected_fragments),
            "f1": _f1_score(answer, expected_fragments),
            "bleu": _bleu_score(answer, expected_fragments),
        }

    def _detect_hallucinations(self, response: RAGResponse) -> Dict[str, bool]:
        support_ratio = _estimate_support_ratio(response.answer, response.sources)
        refusal = "cannot answer" in response.answer.lower()
        return {
            "missing_sources": not response.sources,
            "missing_citations": not _has_source_citations(response.answer),
            "low_support_overlap": support_ratio < self.config.hallucination_overlap_threshold,
            "potential_hallucination": (
                not refusal
                and (not response.sources or support_ratio < self.config.hallucination_overlap_threshold)
            ),
        }

    def _aggregate_retrieval_metrics(self, results: List[QueryResult]) -> Dict[str, float]:
        metrics: Dict[str, List[float]] = {}
        for result in results:
            for key, value in result.retrieval_metrics.items():
                if value is None:
                    continue
                metrics.setdefault(key, []).append(value)
        return {key: statistics.mean(values) for key, values in metrics.items()}

    def _aggregate_answer_metrics(self, results: List[QueryResult]) -> Dict[str, float]:
        metrics: Dict[str, List[float]] = {}
        for result in results:
            for key, value in result.answer_metrics.items():
                if value is None:
                    continue
                metrics.setdefault(key, []).append(value)
        return {key: statistics.mean(values) for key, values in metrics.items()}

    def _aggregate_hallucination_metrics(self, results: List[QueryResult]) -> Dict[str, float]:
        totals = {
            "missing_sources": 0,
            "missing_citations": 0,
            "low_support_overlap": 0,
            "potential_hallucination": 0,
        }
        for result in results:
            for key in totals:
                if result.hallucination_flags.get(key):
                    totals[key] += 1
        total = len(results) or 1
        return {key: value / total for key, value in totals.items()}

    def _collect_cost_stats(self) -> Dict[str, Any]:
        if not self.pipeline.llm_client:
            return {"average_cost_per_query": 0.0, "projected_monthly_cost": 0.0}
        stats = self.pipeline.llm_client.get_cost_stats()
        avg_cost = stats.get("average_cost_per_request", 0.0)
        projected_monthly = avg_cost * 30 * 24 * 60  # 1 QPM baseline
        return {
            "average_cost_per_query": avg_cost,
            "projected_monthly_cost": projected_monthly,
            "model_name": stats.get("model_name"),
        }

    def _compare_with_baseline(
        self,
        baseline: Optional[Dict[str, Any]],
        precision_at_5: List[float],
        latencies: List[float],
    ) -> Dict[str, Any]:
        if not baseline:
            return {"available": False}
        comparison = {"available": True, "tests": {}}
        baseline_precision = baseline.get("per_query", {}).get("precision@5", [])
        baseline_latency = baseline.get("per_query", {}).get("latency", [])
        comparison["tests"]["precision@5"] = _paired_t_test(baseline_precision, precision_at_5)
        comparison["tests"]["latency"] = _paired_t_test(baseline_latency, latencies)
        return comparison

    def _export_results(self, results: Dict[str, Any]) -> None:
        output_path = self.output_dir / f"evaluation_results_{self.config.run_id}.json"
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
        logger.info("Saved evaluation JSON to %s", output_path)

    def _export_markdown_report(self, results: Dict[str, Any]) -> None:
        output_path = self.output_dir / f"evaluation_report_{self.config.run_id}.md"
        lines = [
            "# RAG Evaluation Report",
            "",
            f"- Run ID: `{results['run_id']}`",
            f"- Timestamp: `{results['timestamp']}`",
            "",
            "## Summary",
            f"- Total queries: {results['summary']['total_queries']}",
            f"- Throughput (QPS): {results['summary']['throughput_qps']:.3f}",
            f"- Avg latency (s): {results['summary']['avg_latency_seconds']:.3f}",
        ]
        for key, value in results["summary"]["latency_percentiles"].items():
            lines.append(f"- {key}: {value:.3f}s")
        lines.extend(
            [
                "",
                "## Retrieval Metrics",
            ]
        )
        for key, value in results["retrieval_metrics"].items():
            lines.append(f"- {key}: {value:.3f}")
        lines.extend(
            [
                "",
                "## Answer Quality Metrics",
            ]
        )
        for key, value in results["answer_metrics"].items():
            lines.append(f"- {key}: {value:.3f}")
        lines.extend(
            [
                "",
                "## Hallucination Metrics",
            ]
        )
        for key, value in results["hallucination_metrics"].items():
            lines.append(f"- {key}: {value:.3f}")
        lines.extend(
            [
                "",
                "## Cost Metrics",
            ]
        )
        lines.append(
            f"- Average cost/query: ${results['cost_metrics'].get('average_cost_per_query', 0.0):.6f}"
        )
        lines.append(
            f"- Projected monthly cost: ${results['cost_metrics'].get('projected_monthly_cost', 0.0):.2f}"
        )
        lines.extend(
            [
                "",
                "## Profiling",
                f"- Profile output: `{results['profiling']['profile_path']}`",
            ]
        )
        lines.extend(results["profiling"].get("top_functions", []))
        lines.append("")
        output_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Saved evaluation Markdown to %s", output_path)

    def _generate_visualizations(self, results: List[QueryResult]) -> None:
        try:
            import matplotlib.pyplot as plt
        except Exception:
            logger.warning("matplotlib not available; skipping plots.")
            return

        latencies = [result.latency_seconds for result in results if result.latency_seconds]
        if latencies:
            plt.figure(figsize=(8, 4))
            plt.hist(latencies, bins=10, color="#4C78A8", alpha=0.8)
            plt.title("Latency Distribution")
            plt.xlabel("Latency (s)")
            plt.ylabel("Queries")
            latency_path = self.output_dir / f"latency_distribution_{self.config.run_id}.png"
            plt.tight_layout()
            plt.savefig(latency_path)
            plt.close()

        max_k = max(self.config.k_values)
        precisions = []
        recalls = []
        for k in range(1, max_k + 1):
            precision_vals = []
            recall_vals = []
            for result in results:
                precision = _precision_at_k(result.retrieved_doc_ids, result.relevant_doc_ids, k)
                recall = _recall_at_k(result.retrieved_doc_ids, result.relevant_doc_ids, k)
                if precision is not None:
                    precision_vals.append(precision)
                if recall is not None:
                    recall_vals.append(recall)
            precisions.append(statistics.mean(precision_vals) if precision_vals else 0.0)
            recalls.append(statistics.mean(recall_vals) if recall_vals else 0.0)

        if precisions and recalls:
            plt.figure(figsize=(6, 6))
            plt.plot(recalls, precisions, marker="o")
            plt.title("Precision-Recall Curve")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            pr_path = self.output_dir / f"precision_recall_{self.config.run_id}.png"
            plt.tight_layout()
            plt.savefig(pr_path)
            plt.close()


def pstats_stats(profile: cProfile.Profile) -> str:
    stream = io.StringIO()
    import pstats

    stats = pstats.Stats(profile, stream=stream)
    stats.sort_stats("cumulative")
    stats.print_stats(30)
    return stream.getvalue()


def stats_top_functions(raw_stats: str) -> List[str]:
    lines = raw_stats.splitlines()
    trimmed = lines[-10:] if len(lines) > 10 else lines
    return [f"- {line}" for line in trimmed if line.strip()]


def run_evaluation_sync(
    pipeline: RAGPipeline, test_queries_path: Path, config: Optional[EvaluationConfig] = None
) -> Dict[str, Any]:
    evaluator = Evaluator(pipeline, config=config)
    test_queries = load_test_queries(test_queries_path)
    return asyncio.run(evaluator.run_evaluation(test_queries))
