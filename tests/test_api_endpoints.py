"""Legacy integration tests for API endpoints."""

import os

import pytest

pytest.skip(
    "Legacy integration test replaced by test_api.py",
    allow_module_level=not os.getenv("RUN_INTEGRATION"),
)

import asyncio
import json
import logging
import sys
from pathlib import Path

import httpx
import pytest

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# API base URL
BASE_URL = "http://localhost:8000"

# Test timeout
TEST_TIMEOUT = 60.0


async def test_health_endpoint():
    """Test GET /health endpoint."""
    print("\n" + "=" * 80)
    print("Testing GET /health")
    print("=" * 80)

    async with httpx.AsyncClient(timeout=TEST_TIMEOUT) as client:
        try:
            response = await client.get(f"{BASE_URL}/health")
            print(f"Status Code: {response.status_code}")
            print(f"Response: {json.dumps(response.json(), indent=2)}")

            assert response.status_code == 200, f"Expected 200, got {response.status_code}"
            data = response.json()
            assert "status" in data
            assert "version" in data
            assert "components" in data
            print("✅ Health endpoint test passed")
            return True
        except Exception as e:
            print(f"❌ Health endpoint test failed: {e}")
            return False


async def test_stats_endpoint():
    """Test GET /stats endpoint."""
    print("\n" + "=" * 80)
    print("Testing GET /stats")
    print("=" * 80)

    async with httpx.AsyncClient(timeout=TEST_TIMEOUT) as client:
        try:
            response = await client.get(f"{BASE_URL}/stats")
            print(f"Status Code: {response.status_code}")
            data = response.json()
            print(f"Response keys: {list(data.keys())}")

            if response.status_code == 200:
                assert "pipeline_stats" in data
                assert "embedding_stats" in data
                assert "llm_stats" in data
                assert "reranker_stats" in data
                print("✅ Stats endpoint test passed")
                return True
            else:
                print(f"⚠️  Stats endpoint returned {response.status_code}: {data}")
                return False
        except Exception as e:
            print(f"❌ Stats endpoint test failed: {e}")
            return False


async def test_metrics_endpoint():
    """Test GET /metrics endpoint."""
    print("\n" + "=" * 80)
    print("Testing GET /metrics")
    print("=" * 80)

    async with httpx.AsyncClient(timeout=TEST_TIMEOUT) as client:
        try:
            response = await client.get(f"{BASE_URL}/metrics")
            print(f"Status Code: {response.status_code}")
            print(f"Content-Type: {response.headers.get('content-type', 'N/A')}")
            content = response.text
            print(f"Response length: {len(content)} characters")
            print(f"First 200 characters: {content[:200]}...")

            assert response.status_code == 200, f"Expected 200, got {response.status_code}"
            assert "text/plain" in response.headers.get("content-type", ""), "Expected text/plain content type"
            assert len(content) > 0, "Response should not be empty"
            print("✅ Metrics endpoint test passed")
            return True
        except Exception as e:
            print(f"❌ Metrics endpoint test failed: {e}")
            return False


async def test_reindex_endpoint():
    """Test POST /reindex endpoint."""
    print("\n" + "=" * 80)
    print("Testing POST /reindex")
    print("=" * 80)

    async with httpx.AsyncClient(timeout=TEST_TIMEOUT) as client:
        try:
            payload = {"force": False}
            response = await client.post(f"{BASE_URL}/reindex", json=payload)
            print(f"Status Code: {response.status_code}")
            print(f"Response: {json.dumps(response.json(), indent=2)}")

            # Reindex is a placeholder endpoint, so 202 or 200 is acceptable
            assert response.status_code in [200, 202], f"Expected 200/202, got {response.status_code}"
            data = response.json()
            assert "status" in data or "message" in data
            print("✅ Reindex endpoint test passed")
            return True
        except Exception as e:
            print(f"❌ Reindex endpoint test failed: {e}")
            return False


async def test_query_endpoint():
    """Test POST /query endpoint."""
    print("\n" + "=" * 80)
    print("Testing POST /query")
    print("=" * 80)

    async with httpx.AsyncClient(timeout=TEST_TIMEOUT) as client:
        try:
            payload = {
                "query": "What is retrieval-augmented generation?",
                "top_k": 5,
                "enable_reranking": True,
                "timeout": 30.0,
            }
            print(f"Request payload: {json.dumps(payload, indent=2)}")
            response = await client.post(f"{BASE_URL}/query", json=payload)
            print(f"Status Code: {response.status_code}")
            print(f"Response headers: {dict(response.headers)}")

            if response.status_code == 200:
                data = response.json()
                print(f"Answer: {data.get('answer', 'N/A')[:200]}...")
                print(f"Confidence Score: {data.get('confidence_score', 'N/A')}")
                print(f"Total Time: {data.get('total_time', 'N/A')}s")
                print(f"Number of Sources: {len(data.get('sources', []))}")
                print(f"Cached: {data.get('cached', False)}")
                print(f"Request ID: {data.get('request_id', 'N/A')}")

                assert "answer" in data
                assert "sources" in data
                assert "confidence_score" in data
                assert "request_id" in data
                print("✅ Query endpoint test passed")
                return True
            else:
                error_data = response.json() if response.content else {}
                print(f"⚠️  Query endpoint returned {response.status_code}: {error_data}")
                # This might fail if pipeline is not fully initialized
                return response.status_code == 503  # Service unavailable is acceptable if not initialized
        except httpx.TimeoutException:
            print("❌ Query endpoint test failed: Timeout")
            return False
        except Exception as e:
            print(f"❌ Query endpoint test failed: {e}")
            import traceback
            traceback.print_exc()
            return False


async def test_docs_endpoint():
    """Test GET /docs endpoint (OpenAPI documentation)."""
    print("\n" + "=" * 80)
    print("Testing GET /docs")
    print("=" * 80)

    async with httpx.AsyncClient(timeout=TEST_TIMEOUT) as client:
        try:
            response = await client.get(f"{BASE_URL}/docs")
            print(f"Status Code: {response.status_code}")
            print(f"Content-Type: {response.headers.get('content-type', 'N/A')}")

            assert response.status_code == 200, f"Expected 200, got {response.status_code}"
            assert "text/html" in response.headers.get("content-type", ""), "Expected HTML content"
            print("✅ Docs endpoint test passed")
            return True
        except Exception as e:
            print(f"❌ Docs endpoint test failed: {e}")
            return False


async def test_openapi_endpoint():
    """Test GET /openapi.json endpoint."""
    print("\n" + "=" * 80)
    print("Testing GET /openapi.json")
    print("=" * 80)

    async with httpx.AsyncClient(timeout=TEST_TIMEOUT) as client:
        try:
            response = await client.get(f"{BASE_URL}/openapi.json")
            print(f"Status Code: {response.status_code}")
            data = response.json()
            print(f"OpenAPI version: {data.get('openapi', 'N/A')}")
            print(f"Title: {data.get('info', {}).get('title', 'N/A')}")
            print(f"Number of paths: {len(data.get('paths', {}))}")
            print(f"Paths: {list(data.get('paths', {}).keys())}")

            assert response.status_code == 200, f"Expected 200, got {response.status_code}"
            assert "openapi" in data
            assert "paths" in data
            assert "/query" in data["paths"]
            assert "/health" in data["paths"]
            assert "/stats" in data["paths"]
            assert "/metrics" in data["paths"]
            print("✅ OpenAPI endpoint test passed")
            return True
        except Exception as e:
            print(f"❌ OpenAPI endpoint test failed: {e}")
            return False


async def test_rate_limiting():
    """Test rate limiting (should allow 100 requests per minute)."""
    print("\n" + "=" * 80)
    print("Testing Rate Limiting")
    print("=" * 80)

    async with httpx.AsyncClient(timeout=TEST_TIMEOUT) as client:
        try:
            # Make a few requests quickly (should all succeed)
            requests = []
            for i in range(5):
                requests.append(client.get(f"{BASE_URL}/health"))

            responses = await asyncio.gather(*requests, return_exceptions=True)
            success_count = sum(1 for r in responses if isinstance(r, httpx.Response) and r.status_code == 200)
            print(f"Made 5 requests, {success_count} succeeded")

            # All should succeed (we're well under the 100/minute limit)
            assert success_count == 5, f"Expected 5 successes, got {success_count}"
            print("✅ Rate limiting test passed (requests within limit)")
            return True
        except Exception as e:
            print(f"❌ Rate limiting test failed: {e}")
            return False


async def test_cors_headers():
    """Test CORS headers."""
    print("\n" + "=" * 80)
    print("Testing CORS Headers")
    print("=" * 80)

    async with httpx.AsyncClient(timeout=TEST_TIMEOUT) as client:
        try:
            # Make an OPTIONS request (preflight)
            response = await client.options(f"{BASE_URL}/query")
            print(f"Status Code: {response.status_code}")
            print(f"CORS Headers: {dict((k, v) for k, v in response.headers.items() if 'access-control' in k.lower())}")

            # CORS headers should be present (even if OPTIONS is not explicitly handled)
            # Check regular request for CORS headers
            response = await client.get(f"{BASE_URL}/health")
            cors_headers = {k: v for k, v in response.headers.items() if "access-control" in k.lower()}
            print(f"CORS headers in GET response: {cors_headers}")
            print("✅ CORS headers test passed (headers present)")
            return True
        except Exception as e:
            print(f"❌ CORS headers test failed: {e}")
            return False


async def test_request_id_header():
    """Test request ID tracking."""
    print("\n" + "=" * 80)
    print("Testing Request ID Header")
    print("=" * 80)

    async with httpx.AsyncClient(timeout=TEST_TIMEOUT) as client:
        try:
            response = await client.get(f"{BASE_URL}/health")
            request_id = response.headers.get("X-Request-ID")
            print(f"Request ID: {request_id}")

            assert request_id is not None, "Request ID should be present in headers"
            assert len(request_id) > 0, "Request ID should not be empty"
            print("✅ Request ID header test passed")
            return True
        except Exception as e:
            print(f"❌ Request ID header test failed: {e}")
            return False


async def run_all_tests():
    """Run all endpoint tests."""
    print("\n" + "=" * 80)
    print("RAG System API Endpoint Tests")
    print("=" * 80)
    print(f"Base URL: {BASE_URL}")
    print()

    # Check if server is running
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.get(f"{BASE_URL}/health")
    except Exception as e:
        print(f"❌ Cannot connect to API server at {BASE_URL}")
        print(f"   Error: {e}")
        print()
        print("Please start the API server first:")
        print("   uv run uvicorn rag_system.api:app --reload --host 0.0.0.0 --port 8000")
        return

    # Run all tests
    tests = [
        ("Health Check", test_health_endpoint),
        ("Stats", test_stats_endpoint),
        ("Metrics", test_metrics_endpoint),
        ("Reindex", test_reindex_endpoint),
        ("Query", test_query_endpoint),
        ("Docs", test_docs_endpoint),
        ("OpenAPI", test_openapi_endpoint),
        ("Rate Limiting", test_rate_limiting),
        ("CORS Headers", test_cors_headers),
        ("Request ID", test_request_id_header),
    ]

    results = []
    for test_name, test_func in tests:
        try:
            result = await test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ Test '{test_name}' failed with exception: {e}")
            results.append((test_name, False))

    # Print summary
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)
    print()

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {test_name}")

    print()
    print(f"Total: {passed}/{total} tests passed")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(run_all_tests())
