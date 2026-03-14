"""Legacy sample document loader script."""

import os

import pytest

pytest.skip(
    "Legacy sample document script not part of unit suite",
    allow_module_level=not os.getenv("RUN_INTEGRATION"),
)

from pathlib import Path

from rag_system.document_loader import DocumentLoader

# Path to test documents
TEST_DOCS_DIR = Path(__file__).parent / "test_documents"


def test_sample_documents():
    """Load and display sample documents of each type."""
    loader = DocumentLoader()

    # Sample files to test
    test_files = {
        "TXT": "sample.txt",
        "Markdown": "sample.md",
        "HTML": "sample.html",
        "JSON": "sample.json",
        "JSON Array": "sample_array.json",
    }

    print("=" * 80)
    print("Testing Document Loader - Sample Documents")
    print("=" * 80)
    print()

    for doc_type, filename in test_files.items():
        file_path = TEST_DOCS_DIR / filename

        if not file_path.exists():
            print(f"⚠️  {doc_type} file not found: {file_path}")
            continue

        print(f"\n{'='*80}")
        print(f"📄 {doc_type} Document: {filename}")
        print(f"{'='*80}")

        try:
            doc = loader.load_document(file_path)

            if doc:
                print(f"\n✅ Successfully loaded!")
                print(f"\n📋 Metadata:")
                print(f"   - ID: {doc.doc_id}")
                print(f"   - Filename: {doc.metadata.get('filename')}")
                print(f"   - Type: {doc.metadata.get('type')}")
                print(f"   - Size: {doc.metadata.get('size')} bytes")
                print(f"   - Date: {doc.metadata.get('date')}")

                print(f"\n📝 Content Preview (first 500 chars):")
                print("-" * 80)
                content_preview = doc.content[:500]
                if len(doc.content) > 500:
                    content_preview += "\n... (truncated)"
                print(content_preview)
                print("-" * 80)
                print(f"📊 Total content length: {len(doc.content)} characters")
            else:
                print(f"❌ Failed to load document (returned None)")

        except Exception as e:
            print(f"❌ Error loading document: {e}")

        print()

    print("=" * 80)
    print("Testing complete!")
    print("=" * 80)


if __name__ == "__main__":
    test_sample_documents()
