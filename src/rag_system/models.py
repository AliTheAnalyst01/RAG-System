"""Data models for the RAG system."""

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class Document(BaseModel):
    """Standardized document model with content and metadata."""

    model_config = ConfigDict(
        json_encoders={datetime: lambda v: v.isoformat() if v else None}
    )

    content: str = Field(..., description="Text content of the document")
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Document metadata (filename, source, type, date, etc.)"
    )
    doc_id: str = Field(default_factory=lambda: str(uuid4()), description="Unique document identifier")

    def __str__(self) -> str:
        """String representation of the document."""
        content_preview = (
            self.content[:100] + "..." if len(self.content) > 100 else self.content
        )
        return f"Document(id={self.doc_id}, type={self.metadata.get('type', 'unknown')}, content_preview={content_preview!r})"


class Chunk(BaseModel):
    """Text chunk model with content and metadata."""

    model_config = ConfigDict(
        json_encoders={datetime: lambda v: v.isoformat() if v else None}
    )

    content: str = Field(..., description="Text content of the chunk")
    chunk_id: str = Field(default_factory=lambda: str(uuid4()), description="Unique chunk identifier")
    parent_doc_id: str = Field(..., description="ID of the parent document")
    chunk_index: int = Field(..., description="Index of this chunk in the document")
    token_count: int = Field(..., description="Number of tokens in this chunk")
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional chunk metadata"
    )

    def __str__(self) -> str:
        """String representation of the chunk."""
        content_preview = (
            self.content[:100] + "..." if len(self.content) > 100 else self.content
        )
        return (
            f"Chunk(id={self.chunk_id}, parent_doc={self.parent_doc_id}, "
            f"index={self.chunk_index}, tokens={self.token_count}, "
            f"content_preview={content_preview!r})"
        )


class ScoredChunk(BaseModel):
    """Chunk with retrieval score."""

    model_config = ConfigDict(
        json_encoders={datetime: lambda v: v.isoformat() if v else None}
    )

    chunk: Chunk = Field(..., description="The chunk")
    score: float = Field(..., description="Retrieval score")
    bm25_score: Optional[float] = Field(None, description="BM25 score if available")
    vector_score: Optional[float] = Field(None, description="Vector similarity score if available")
    rank: Optional[int] = Field(None, description="Rank in results")

    def __str__(self) -> str:
        """String representation of the scored chunk."""
        return f"ScoredChunk(score={self.score:.4f}, bm25={self.bm25_score}, vector={self.vector_score}, chunk_id={self.chunk.chunk_id})"


class RAGResponse(BaseModel):
    """Response from RAG pipeline."""

    model_config = ConfigDict(
        json_encoders={datetime: lambda v: v.isoformat() if v else None}
    )

    answer: str = Field(..., description="Generated answer")
    sources: List[Dict[str, Any]] = Field(
        default_factory=list, description="Source documents/chunks used for the answer"
    )
    confidence_score: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence score for the answer (0.0-1.0)"
    )
    retrieval_time: float = Field(..., description="Time taken for retrieval (seconds)")
    reranking_time: float = Field(..., description="Time taken for reranking (seconds)")
    generation_time: float = Field(..., description="Time taken for LLM generation (seconds)")
    total_time: float = Field(..., description="Total pipeline execution time (seconds)")
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata (query, tokens, etc.)"
    )

    def __str__(self) -> str:
        """String representation of the RAG response."""
        return (
            f"RAGResponse(answer={self.answer[:100]}..., "
            f"confidence={self.confidence_score:.3f}, "
            f"total_time={self.total_time:.3f}s, "
            f"sources={len(self.sources)})"
        )
