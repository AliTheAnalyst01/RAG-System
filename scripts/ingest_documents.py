#!/usr/bin/env python3
"""
Document Ingestion Script for RAG System

Loads documents from data/raw/, chunks them, generates embeddings,
and indexes them into Weaviate.

Usage:
    python scripts/ingest_documents.py [--source SOURCE] [--force]
    
    --source: Which data source to index (python_docs, arxiv_papers, 
              wikipedia, github_markdown, or all). Default: all
    --force: Delete existing collection before indexing
"""

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

# Add src to path for imports
BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from rag_system.chunking import FixedSizeChunker
from rag_system.document_loader import DocumentLoader
from rag_system.embedding_manager import EmbeddingManager
from rag_system.vector_store import WeaviateStore

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


async def ingest_documents(
    data_dir: Path,
    source: str = "all",
    force: bool = False,
    chunk_size: int = 512,
    overlap: int = 128,
    batch_size: int = 32,
):
    """
    Ingest documents from data directory into Weaviate.
    
    Args:
        data_dir: Path to data/raw directory
        source: Which source to index (python_docs, arxiv_papers, wikipedia, 
                github_markdown, or all)
        force: Whether to delete existing collection before indexing
        chunk_size: Token size for chunking
        overlap: Token overlap between chunks
        batch_size: Batch size for embedding generation
    """
    logger.info("Starting document ingestion...")
    
    # Initialize components
    logger.info("Initializing components...")
    vector_store = WeaviateStore(collection_name="DocumentChunk")
    embedding_manager = EmbeddingManager(
        model_name="all-MiniLM-L6-v2", batch_size=batch_size
    )
    document_loader = DocumentLoader()
    chunker = FixedSizeChunker(chunk_size=chunk_size, overlap=overlap)
    
    # Create schema if needed
    logger.info("Setting up Weaviate schema...")
    if force:
        logger.warning("Force flag set - deleting existing collection")
        try:
            vector_store.delete_collection()
        except Exception as e:
            logger.warning(f"Error deleting collection (may not exist): {e}")
    
    vector_store.create_schema(vector_dimension=384)  # all-MiniLM-L6-v2 has 384 dimensions
    
    # Determine which sources to process
    sources_to_process = []
    if source == "all":
        sources_to_process = ["python_docs", "arxiv_papers", "wikipedia", "github_markdown"]
    else:
        sources_to_process = [source]
    
    # Load and process documents
    all_chunks = []
    total_docs = 0
    
    for source_name in sources_to_process:
        source_dir = data_dir / source_name
        if not source_dir.exists():
            logger.warning(f"Source directory {source_dir} does not exist, skipping")
            continue
        
        logger.info(f"Processing {source_name}...")
        
        # Load documents from directory
        try:
            documents = document_loader.load_directory(source_dir, recursive=False)
            logger.info(f"Loaded {len(documents)} documents from {source_name}")
            
            # Chunk documents
            for doc in documents:
                chunks = chunker.chunk(doc)
                all_chunks.extend(chunks)
            
            total_docs += len(documents)
            logger.info(f"Created {len(all_chunks)} total chunks so far from {total_docs} documents")
            
        except Exception as e:
            logger.error(f"Error processing {source_name}: {e}", exc_info=True)
            continue
    
    if not all_chunks:
        logger.error("No chunks to index. Make sure documents exist in data/raw/")
        return
    
    logger.info(f"Total: {len(all_chunks)} chunks from {total_docs} documents")
    
    # Generate embeddings and index
    logger.info("Generating embeddings and indexing chunks...")
    
    try:
        # Generate embeddings in batches
        texts = [chunk.content for chunk in all_chunks]
        logger.info(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = await embedding_manager.embed_batch(texts)
        logger.info(f"Generated {len(embeddings)} embeddings")
        
        # Index in Weaviate
        logger.info("Indexing chunks into Weaviate...")
        added_count = vector_store.add_chunks(all_chunks, embeddings)
        logger.info(f"Successfully indexed {added_count} chunks into Weaviate")
        
        # Get stats
        stats = vector_store.get_stats()
        logger.info(f"Collection stats: {stats}")
        
    except Exception as e:
        logger.error(f"Error during indexing: {e}", exc_info=True)
        raise
    
    logger.info("Document ingestion completed successfully!")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Ingest documents into RAG system")
    parser.add_argument(
        "--source",
        type=str,
        default="all",
        choices=["all", "python_docs", "arxiv_papers", "wikipedia", "github_markdown"],
        help="Which data source to index (default: all)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete existing collection before indexing",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to data/raw directory (default: <project_root>/data/raw)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Token size for chunking (default: 512)",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=128,
        help="Token overlap between chunks (default: 128)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding generation (default: 32)",
    )
    
    args = parser.parse_args()
    
    # Determine data directory
    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        data_dir = BASE_DIR / "data" / "raw"
    
    if not data_dir.exists():
        logger.error(f"Data directory {data_dir} does not exist")
        sys.exit(1)
    
    # Run ingestion
    try:
        asyncio.run(
            ingest_documents(
                data_dir=data_dir,
                source=args.source,
                force=args.force,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                batch_size=args.batch_size,
            )
        )
    except KeyboardInterrupt:
        logger.warning("Ingestion interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error during ingestion: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()