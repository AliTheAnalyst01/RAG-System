"""Vector store integration with Weaviate for semantic search."""

import json
import logging
import os
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import weaviate
import weaviate.classes.config as wvc
from weaviate.config import AdditionalConfig, ConnectionConfig
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from .models import Chunk

# Configure logger
logger = logging.getLogger(__name__)

# Default collection/class name
DEFAULT_COLLECTION_NAME = "DocumentChunk"


class WeaviateStore:
    """
    Vector store using Weaviate for storing and searching document chunks.

    Provides methods for schema management, batch insertion, and semantic search
    with error handling and retry logic.
    """

    def __init__(
        self,
        url: Optional[str] = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        batch_size: int = 100,
    ):
        """
        Initialize Weaviate vector store.

        Args:
            url: Weaviate server URL (defaults to WEAVIATE_URL env var)
            collection_name: Name of the Weaviate collection/class
            batch_size: Batch size for batch insertion
        """
        self.collection_name = collection_name
        self.batch_size = batch_size
        self.logger = logging.getLogger(self.__class__.__name__)

        # Get Weaviate URL from environment or use default
        if url is None:
            url = os.getenv("WEAVIATE_URL", "http://localhost:8080")

        # Initialize Weaviate client (v4 API)
        try:
            parsed_url = urlparse(url)
            host = parsed_url.hostname or "localhost"
            port = parsed_url.port or 8080
            scheme = parsed_url.scheme or "http"

            pool_connections = int(os.getenv("WEAVIATE_POOL_CONNECTIONS", "20"))
            pool_maxsize = int(os.getenv("WEAVIATE_POOL_MAXSIZE", "100"))
            pool_retries = int(os.getenv("WEAVIATE_POOL_RETRIES", "3"))
            pool_timeout = int(os.getenv("WEAVIATE_POOL_TIMEOUT", "5"))
            additional_config = AdditionalConfig(
                connection=ConnectionConfig(
                    session_pool_connections=pool_connections,
                    session_pool_maxsize=pool_maxsize,
                    session_pool_max_retries=pool_retries,
                    session_pool_timeout=pool_timeout,
                )
            )

            if scheme == "https":
                self.client = weaviate.connect_to_cloud(
                    cluster_url=url,
                    auth_credentials=weaviate.auth.AuthApiKey(api_key=os.getenv("WEAVIATE_API_KEY", "")),
                )
            else:
                self.client = weaviate.connect_to_local(
                    host=host, port=port, grpc_port=50051, additional_config=additional_config
                )

            # Test connection
            if not self.client.is_ready():
                raise ConnectionError("Weaviate connection is not ready")

            self.logger.info(f"Connected to Weaviate at {url}")

        except Exception as e:
            self.logger.error(f"Failed to connect to Weaviate at {url}: {e}")
            raise ConnectionError(f"Could not connect to Weaviate at {url}") from e

        self.logger.info(f"Initialized WeaviateStore with collection: {collection_name}")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ConnectionError, Exception)),
    )
    def create_schema(self, vector_dimension: int = 384) -> None:
        """
        Create Weaviate schema for document chunks.

        Args:
            vector_dimension: Dimension of the embedding vectors

        Raises:
            Exception: If schema creation fails
        """
        try:
            self.logger.info(f"Creating schema for collection: {self.collection_name}")

            # Check if collection already exists
            if self.client.collections.exists(self.collection_name):
                self.logger.warning(
                    f"Collection {self.collection_name} already exists. Skipping schema creation."
                )
                return

            # Create collection with v4 API
            self.client.collections.create(
                name=self.collection_name,
                vectorizer_config=wvc.Configure.Vectorizer.none(),
                vector_index_config=wvc.Configure.VectorIndex.hnsw(
                    distance_metric=wvc.VectorDistances.COSINE
                ),
                properties=[
                    wvc.Property(
                        name="content",
                        data_type=wvc.DataType.TEXT,
                        description="Text content of the chunk",
                    ),
                    wvc.Property(
                        name="chunk_id",
                        data_type=wvc.DataType.TEXT,
                        description="Unique chunk identifier",
                    ),
                    wvc.Property(
                        name="doc_id",
                        data_type=wvc.DataType.TEXT,
                        description="Parent document identifier",
                    ),
                    wvc.Property(
                        name="chunk_index",
                        data_type=wvc.DataType.INT,
                        description="Index of chunk in parent document",
                    ),
                    wvc.Property(
                        name="token_count",
                        data_type=wvc.DataType.INT,
                        description="Number of tokens in the chunk",
                    ),
                    wvc.Property(
                        name="metadata",
                        data_type=wvc.DataType.TEXT,
                        description="Additional chunk metadata (JSON string)",
                    ),
                ],
            )

            self.logger.info(f"Successfully created collection: {self.collection_name}")

        except Exception as e:
            self.logger.error(f"Error creating schema: {e}", exc_info=True)
            raise

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ConnectionError, Exception)),
    )
    def add_chunks(self, chunks: List[Chunk], embeddings: List[List[float]]) -> int:
        """
        Add chunks and their embeddings to Weaviate (batch insertion).

        Args:
            chunks: List of Chunk objects
            embeddings: List of embedding vectors (one per chunk)

        Returns:
            Number of chunks successfully added

        Raises:
            ValueError: If chunks and embeddings lists don't match in length
        """
        if len(chunks) != len(embeddings):
            raise ValueError(f"Chunks ({len(chunks)}) and embeddings ({len(embeddings)}) must have same length")

        if not chunks:
            self.logger.warning("No chunks to add")
            return 0

        try:
            self.logger.info(f"Adding {len(chunks)} chunks to Weaviate (batch size: {self.batch_size})")

            # Get collection
            collection = self.client.collections.get(self.collection_name)

            added_count = 0

            # Process in batches
            for batch_start in range(0, len(chunks), self.batch_size):
                batch_end = min(batch_start + self.batch_size, len(chunks))
                batch_chunks = chunks[batch_start:batch_end]
                batch_embeddings = embeddings[batch_start:batch_end]

                try:
                    # Prepare batch data
                    with collection.batch.dynamic() as batch:
                        for chunk, embedding in zip(batch_chunks, batch_embeddings):
                            # Convert embedding to list if needed
                            if not isinstance(embedding, list):
                                embedding = embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)

                            # Prepare properties (metadata as JSON string)
                            properties = {
                                "content": chunk.content,
                                "chunk_id": chunk.chunk_id,
                                "doc_id": chunk.parent_doc_id,
                                "chunk_index": chunk.chunk_index,
                                "token_count": chunk.token_count,
                                "metadata": json.dumps(chunk.metadata) if isinstance(chunk.metadata, dict) else json.dumps({}),
                            }

                            # Add to batch
                            batch.add_object(
                                properties=properties,
                                vector=embedding,
                                uuid=chunk.chunk_id,
                            )

                    added_count += len(batch_chunks)
                    self.logger.debug(
                        f"Added batch {batch_start // self.batch_size + 1} "
                        f"({len(batch_chunks)} chunks)"
                    )

                except Exception as e:
                    self.logger.error(f"Error adding batch {batch_start // self.batch_size + 1}: {e}", exc_info=True)
                    # Continue with next batch

            self.logger.info(f"Successfully added {added_count} chunks to Weaviate")
            return added_count

        except Exception as e:
            self.logger.error(f"Error adding chunks: {e}", exc_info=True)
            raise

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ConnectionError, Exception)),
    )
    def semantic_search(
        self, query_embedding: List[float], top_k: int = 20, additional_properties: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform semantic search using query embedding.

        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            additional_properties: Additional properties to return in results (not used in v4)

        Returns:
            List of search results with chunks and metadata

        Raises:
            Exception: If search fails
        """
        if not query_embedding:
            raise ValueError("Query embedding cannot be empty")

        try:
            self.logger.debug(f"Performing semantic search (top_k={top_k})")

            # Get collection
            collection = self.client.collections.get(self.collection_name)

            # Convert embedding to list if needed
            if not isinstance(query_embedding, list):
                query_embedding = query_embedding.tolist() if hasattr(query_embedding, "tolist") else list(query_embedding)

            # Perform search using v4 API
            import weaviate.classes.query as wvq
            response = collection.query.near_vector(
                near_vector=query_embedding,
                limit=top_k,
                return_metadata=wvq.MetadataQuery(distance=True),
            )

            # Format results
            results = []
            for obj in response.objects:
                result = {
                    "chunk_id": obj.properties.get("chunk_id"),
                    "doc_id": obj.properties.get("doc_id"),
                    "content": obj.properties.get("content"),
                    "chunk_index": obj.properties.get("chunk_index"),
                    "token_count": obj.properties.get("token_count"),
                    "metadata": json.loads(obj.properties.get("metadata", "{}")) if isinstance(obj.properties.get("metadata"), str) else obj.properties.get("metadata", {}),
                    "distance": obj.metadata.distance if obj.metadata and hasattr(obj.metadata, "distance") else None,
                }
                results.append(result)

            self.logger.debug(f"Semantic search returned {len(results)} results")
            return results

        except Exception as e:
            self.logger.error(f"Error performing semantic search: {e}", exc_info=True)
            raise

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((ConnectionError, Exception)),
    )
    def delete_collection(self) -> None:
        """
        Delete the collection from Weaviate.

        Raises:
            Exception: If deletion fails
        """
        try:
            self.logger.info(f"Deleting collection: {self.collection_name}")

            if self.client.collections.exists(self.collection_name):
                self.client.collections.delete(self.collection_name)
                self.logger.info(f"Successfully deleted collection: {self.collection_name}")
            else:
                self.logger.warning(f"Collection {self.collection_name} does not exist")

        except Exception as e:
            self.logger.error(f"Error deleting collection: {e}", exc_info=True)
            raise

    def fetch_all_chunks(self) -> List[Dict[str, Any]]:
        """
        Fetch all chunks from Weaviate collection.

        Returns:
            List of chunk dictionaries with all properties
        """
        try:
            if not self.client.collections.exists(self.collection_name):
                self.logger.warning(f"Collection {self.collection_name} does not exist")
                return []

            collection = self.client.collections.get(self.collection_name)
            chunks = []

            # Use iterator to fetch all objects efficiently
            for obj in collection.iterator():
                chunk = {
                    "chunk_id": obj.properties.get("chunk_id"),
                    "doc_id": obj.properties.get("doc_id"),
                    "content": obj.properties.get("content"),
                    "chunk_index": obj.properties.get("chunk_index"),
                    "token_count": obj.properties.get("token_count"),
                    "metadata": json.loads(obj.properties.get("metadata", "{}")) if isinstance(obj.properties.get("metadata"), str) else obj.properties.get("metadata", {}),
                }
                chunks.append(chunk)

            self.logger.info(f"Fetched {len(chunks)} chunks from Weaviate")
            return chunks

        except Exception as e:
            self.logger.error(f"Error fetching chunks from Weaviate: {e}", exc_info=True)
            raise

    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the collection.

        Returns:
            Dictionary with collection statistics
        """
        try:
            if not self.client.collections.exists(self.collection_name):
                return {
                    "collection_name": self.collection_name,
                    "exists": False,
                    "total_chunks": 0,
                }

            collection = self.client.collections.get(self.collection_name)

            # Get total count using aggregate
            result = collection.aggregate.over_all(total_count=True)
            total_count = result.total_count if hasattr(result, "total_count") else 0

            return {
                "collection_name": self.collection_name,
                "exists": True,
                "total_chunks": total_count,
            }

        except Exception as e:
            self.logger.warning(f"Error getting stats: {e}")
            return {
                "collection_name": self.collection_name,
                "exists": False,
                "error": str(e),
            }

    def close(self) -> None:
        """Close the Weaviate client connection."""
        try:
            if hasattr(self.client, "close"):
                self.client.close()
            self.logger.info("Closed Weaviate connection")
        except Exception as e:
            self.logger.warning(f"Error closing connection: {e}")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
