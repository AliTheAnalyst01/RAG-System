"""Legacy integration tests for Weaviate vector store."""

import os

import pytest

pytest.skip(
    "Legacy integration test relies on external Weaviate",
    allow_module_level=not os.getenv("RUN_INTEGRATION"),
)

import logging
import sys
from pathlib import Path

from rag_system.vector_store import WeaviateStore

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def test_weaviate_connection():
    """Test Weaviate connection and schema creation."""
    print("=" * 80)
    print("Testing Weaviate Vector Store")
    print("=" * 80)
    print()

    # Initialize vector store
    print("🔧 Initializing Weaviate Store...")
    try:
        store = WeaviateStore(
            url="http://localhost:8080",
            collection_name="DocumentChunk",
            batch_size=100,
        )
        print("✅ Successfully connected to Weaviate")
        print()
    except Exception as e:
        print(f"❌ Failed to connect to Weaviate: {e}")
        print()
        print("💡 Make sure Weaviate is running:")
        print("   docker run -p 8080:8080 weaviate/weaviate")
        print()
        return False

    # Test schema creation
    print("=" * 80)
    print("📋 Test 1: Schema Creation")
    print("=" * 80)
    print()

    try:
        store.create_schema(vector_dimension=384)
        print("✅ Successfully created schema")
        print(f"   Collection name: {store.collection_name}")
        print()
    except Exception as e:
        print(f"❌ Failed to create schema: {e}")
        import traceback
        traceback.print_exc()
        print()
        return False

    # Test stats
    print("=" * 80)
    print("📊 Test 2: Get Statistics")
    print("=" * 80)
    print()

    try:
        stats = store.get_stats()
        print(f"✅ Retrieved statistics:")
        print(f"   Collection name: {stats.get('collection_name')}")
        print(f"   Exists: {stats.get('exists')}")
        print(f"   Total chunks: {stats.get('total_chunks', 0)}")
        print()
    except Exception as e:
        print(f"⚠️  Failed to get stats: {e}")
        print()

    # Test collection deletion (optional, for cleanup)
    # Uncomment the following lines to test deletion:
    # print("=" * 80)
    # print("🧹 Test 3: Collection Deletion (cleanup)")
    # print("=" * 80)
    # print()
    # try:
    #     store.delete_collection()
    #     print("✅ Successfully deleted collection")
    #     print()
    # except Exception as e:
    #     print(f"⚠️  Failed to delete collection: {e}")
    #     print()

    # Close connection
    try:
        store.close()
        print("✅ Closed Weaviate connection")
        print()
    except Exception as e:
        print(f"⚠️  Error closing connection: {e}")
        print()

    print("=" * 80)
    print("✅ Testing complete!")
    print("=" * 80)

    return True


if __name__ == "__main__":
    success = test_weaviate_connection()
    sys.exit(0 if success else 1)
