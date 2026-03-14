"""Unit tests for monitoring and metrics."""

import asyncio
import time

import pytest
from prometheus_client import generate_latest

from rag_system.monitoring import get_metrics_collector, track_endpoint_timing, track_timing


def test_metrics_collector_singleton():
    metrics1 = get_metrics_collector()
    metrics2 = get_metrics_collector()
    assert metrics1 is metrics2

    metrics1.increment_query("test", "success")
    metrics1.increment_cache_hit("response")
    metrics1.observe_query_latency(0.1, "test", "success")
    metrics1.observe_retrieval_latency(0.05, "hybrid")
    metrics1.observe_llm_latency(0.2, "gemini-2.0-flash", "success")
    metrics1.set_active_requests(1, "test")
    metrics1.observe_cost(0.01, "gemini-2.0-flash")
    metrics1.track_low_confidence(0.2)


def test_track_timing_contextmanager():
    with track_timing("retrieval_latency", {"retrieval_type": "hybrid"}):
        time.sleep(0.01)
    with track_timing("llm_latency", {"model_used": "gemini-2.0-flash", "status": "success"}):
        time.sleep(0.01)


@track_endpoint_timing("test_endpoint")
async def _async_endpoint():
    await asyncio.sleep(0.01)
    return {"status": "success"}


@track_endpoint_timing("test_sync_endpoint")
def _sync_endpoint():
    time.sleep(0.01)
    return {"status": "success"}


@pytest.mark.asyncio
async def test_endpoint_decorators():
    result = await _async_endpoint()
    assert result["status"] == "success"
    result = _sync_endpoint()
    assert result["status"] == "success"


def test_metrics_export_contains_expected_metrics():
    metrics_text = generate_latest().decode("utf-8")
    assert "rag_total_queries" in metrics_text
    assert "rag_query_latency_seconds" in metrics_text
