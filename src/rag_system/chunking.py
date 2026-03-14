"""Chunking strategies for splitting documents into smaller pieces."""

import logging
import re
from abc import ABC, abstractmethod
from typing import List

import tiktoken

from .models import Chunk, Document

# Configure logger
logger = logging.getLogger(__name__)

# Initialize tiktoken encoder (cl100k_base encoding for GPT models)
ENCODER = tiktoken.get_encoding("cl100k_base")


class Chunker(ABC):
    """Abstract base class for chunking strategies."""

    @abstractmethod
    def chunk(self, document: Document) -> List[Chunk]:
        """
        Split a document into chunks.

        Args:
            document: Document to chunk

        Returns:
            List of Chunk objects
        """
        pass

    def _count_tokens(self, text: str) -> int:
        """
        Count the number of tokens in text using tiktoken.

        Args:
            text: Text to count tokens for

        Returns:
            Number of tokens
        """
        return len(ENCODER.encode(text))


class FixedSizeChunker(Chunker):
    """
    Fixed-size chunking strategy.

    Splits documents into chunks of fixed token size with overlap.
    Default: 512 tokens per chunk, 128 tokens overlap.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 128):
        """
        Initialize the fixed-size chunker.

        Args:
            chunk_size: Target number of tokens per chunk
            overlap: Number of tokens to overlap between chunks
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0:
            raise ValueError("overlap must be non-negative")
        if overlap >= chunk_size:
            raise ValueError("overlap must be less than chunk_size")

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.logger = logging.getLogger(self.__class__.__name__)

    def chunk(self, document: Document) -> List[Chunk]:
        """
        Split a document into fixed-size chunks with overlap.

        Args:
            document: Document to chunk

        Returns:
            List of Chunk objects
        """
        text = document.content
        if not text or not text.strip():
            self.logger.warning(f"Empty document content for {document.doc_id}")
            return []

        # Encode text to tokens
        tokens = ENCODER.encode(text)
        total_tokens = len(tokens)

        if total_tokens == 0:
            self.logger.warning(f"No tokens found in document {document.doc_id}")
            return []

        chunks = []
        start_idx = 0
        chunk_index = 0

        while start_idx < total_tokens:
            # Determine end index for this chunk
            end_idx = min(start_idx + self.chunk_size, total_tokens)

            # Extract tokens for this chunk
            chunk_tokens = tokens[start_idx:end_idx]
            chunk_text = ENCODER.decode(chunk_tokens)

            # Create chunk
            chunk = Chunk(
                content=chunk_text,
                parent_doc_id=document.doc_id,
                chunk_index=chunk_index,
                token_count=len(chunk_tokens),
                metadata={
                    "chunk_size": self.chunk_size,
                    "overlap": self.overlap,
                    "start_token_idx": start_idx,
                    "end_token_idx": end_idx,
                    **document.metadata,  # Include parent document metadata
                },
            )

            chunks.append(chunk)
            chunk_index += 1

            # Move start index forward (accounting for overlap)
            if end_idx >= total_tokens:
                break
            start_idx = end_idx - self.overlap

        self.logger.info(
            f"Created {len(chunks)} fixed-size chunks from document {document.doc_id} "
            f"(avg size: {sum(c.token_count for c in chunks) / len(chunks):.1f} tokens)"
        )

        return chunks


class SemanticChunker(Chunker):
    """
    Semantic chunking strategy.

    Splits documents on sentence boundaries, keeping chunks within a token range.
    Default: 256-512 tokens per chunk.
    """

    def __init__(self, min_chunk_size: int = 256, max_chunk_size: int = 512):
        """
        Initialize the semantic chunker.

        Args:
            min_chunk_size: Minimum number of tokens per chunk
            max_chunk_size: Maximum number of tokens per chunk
        """
        if min_chunk_size <= 0 or max_chunk_size <= 0:
            raise ValueError("chunk sizes must be positive")
        if min_chunk_size >= max_chunk_size:
            raise ValueError("min_chunk_size must be less than max_chunk_size")

        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.logger = logging.getLogger(self.__class__.__name__)

        # Sentence boundary pattern (handles common punctuation)
        self.sentence_pattern = re.compile(
            r'(?<=[.!?])\s+(?=[A-Z])|(?<=[.!?])\s+(?=\n)|(?<=\n)\s*(?=[A-Z])',
            re.MULTILINE
        )

    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.

        Args:
            text: Text to split

        Returns:
            List of sentences
        """
        # Split on sentence boundaries
        sentences = self.sentence_pattern.split(text)

        # Clean up sentences (remove empty strings, strip whitespace)
        sentences = [s.strip() for s in sentences if s.strip()]

        # If no sentence boundaries found, split on newlines
        if len(sentences) == 1 and '\n' in text:
            sentences = [s.strip() for s in text.split('\n') if s.strip()]

        return sentences

    def chunk(self, document: Document) -> List[Chunk]:
        """
        Split a document into semantic chunks based on sentence boundaries.

        Args:
            document: Document to chunk

        Returns:
            List of Chunk objects
        """
        text = document.content
        if not text or not text.strip():
            self.logger.warning(f"Empty document content for {document.doc_id}")
            return []

        # Split into sentences
        sentences = self._split_into_sentences(text)

        if not sentences:
            self.logger.warning(f"No sentences found in document {document.doc_id}")
            return []

        chunks = []
        current_chunk_sentences = []
        current_chunk_tokens = 0
        chunk_index = 0

        for sentence in sentences:
            sentence_tokens = self._count_tokens(sentence)

            # If a single sentence exceeds max_chunk_size, split it
            if sentence_tokens > self.max_chunk_size:
                # Add current chunk if it exists
                if current_chunk_sentences:
                    chunk_text = " ".join(current_chunk_sentences)
                    chunk = Chunk(
                        content=chunk_text,
                        parent_doc_id=document.doc_id,
                        chunk_index=chunk_index,
                        token_count=self._count_tokens(chunk_text),
                        metadata={
                            "min_chunk_size": self.min_chunk_size,
                            "max_chunk_size": self.max_chunk_size,
                            "chunk_strategy": "semantic",
                            **document.metadata,
                        },
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                    current_chunk_sentences = []
                    current_chunk_tokens = 0

                # Split the long sentence into smaller pieces (word boundaries)
                words = sentence.split()
                current_sentence_words = []
                current_sentence_tokens = 0

                for word in words:
                    word_tokens = self._count_tokens(word + " ")
                    if current_sentence_tokens + word_tokens > self.max_chunk_size:
                        if current_sentence_words:
                            partial_sentence = " ".join(current_sentence_words)
                            chunk = Chunk(
                                content=partial_sentence,
                                parent_doc_id=document.doc_id,
                                chunk_index=chunk_index,
                                token_count=self._count_tokens(partial_sentence),
                                metadata={
                                    "min_chunk_size": self.min_chunk_size,
                                    "max_chunk_size": self.max_chunk_size,
                                    "chunk_strategy": "semantic",
                                    "note": "long sentence split",
                                    **document.metadata,
                                },
                            )
                            chunks.append(chunk)
                            chunk_index += 1
                        current_sentence_words = [word]
                        current_sentence_tokens = word_tokens
                    else:
                        current_sentence_words.append(word)
                        current_sentence_tokens += word_tokens

                # Add remaining words as a sentence
                if current_sentence_words:
                    current_chunk_sentences.append(" ".join(current_sentence_words))
                    current_chunk_tokens = self._count_tokens(" ".join(current_chunk_sentences))

            # Check if adding this sentence would exceed max_chunk_size
            elif current_chunk_tokens + sentence_tokens > self.max_chunk_size:
                # If current chunk is at least min_chunk_size, finalize it
                if current_chunk_tokens >= self.min_chunk_size:
                    chunk_text = " ".join(current_chunk_sentences)
                    chunk = Chunk(
                        content=chunk_text,
                        parent_doc_id=document.doc_id,
                        chunk_index=chunk_index,
                        token_count=self._count_tokens(chunk_text),
                        metadata={
                            "min_chunk_size": self.min_chunk_size,
                            "max_chunk_size": self.max_chunk_size,
                            "chunk_strategy": "semantic",
                            **document.metadata,
                        },
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                    current_chunk_sentences = [sentence]
                    current_chunk_tokens = sentence_tokens
                else:
                    # If below min, add sentence anyway (will exceed max, but better than tiny chunks)
                    current_chunk_sentences.append(sentence)
                    current_chunk_tokens += sentence_tokens

            else:
                # Add sentence to current chunk
                current_chunk_sentences.append(sentence)
                current_chunk_tokens += sentence_tokens

        # Add final chunk if it exists
        if current_chunk_sentences:
            chunk_text = " ".join(current_chunk_sentences)
            chunk = Chunk(
                content=chunk_text,
                parent_doc_id=document.doc_id,
                chunk_index=chunk_index,
                token_count=self._count_tokens(chunk_text),
                metadata={
                    "min_chunk_size": self.min_chunk_size,
                    "max_chunk_size": self.max_chunk_size,
                    "chunk_strategy": "semantic",
                    **document.metadata,
                },
            )
            chunks.append(chunk)

        self.logger.info(
            f"Created {len(chunks)} semantic chunks from document {document.doc_id} "
            f"(avg size: {sum(c.token_count for c in chunks) / len(chunks):.1f} tokens)"
        )

        return chunks


def compare_chunking_strategies(
    document: Document, fixed_chunker: FixedSizeChunker, semantic_chunker: SemanticChunker
) -> dict:
    """
    Compare two chunking strategies on a document.

    Args:
        document: Document to compare chunking on
        fixed_chunker: FixedSizeChunker instance
        semantic_chunker: SemanticChunker instance

    Returns:
        Dictionary with comparison statistics
    """
    # Generate chunks
    fixed_chunks = fixed_chunker.chunk(document)
    semantic_chunks = semantic_chunker.chunk(document)

    # Calculate statistics
    fixed_stats = {
        "num_chunks": len(fixed_chunks),
        "avg_tokens": sum(c.token_count for c in fixed_chunks) / len(fixed_chunks) if fixed_chunks else 0,
        "min_tokens": min((c.token_count for c in fixed_chunks), default=0),
        "max_tokens": max((c.token_count for c in fixed_chunks), default=0),
        "total_tokens": sum(c.token_count for c in fixed_chunks),
    }

    semantic_stats = {
        "num_chunks": len(semantic_chunks),
        "avg_tokens": sum(c.token_count for c in semantic_chunks) / len(semantic_chunks) if semantic_chunks else 0,
        "min_tokens": min((c.token_count for c in semantic_chunks), default=0),
        "max_tokens": max((c.token_count for c in semantic_chunks), default=0),
        "total_tokens": sum(c.token_count for c in semantic_chunks),
    }

    return {
        "document_id": document.doc_id,
        "document_tokens": fixed_chunker._count_tokens(document.content),
        "fixed_size": fixed_stats,
        "semantic": semantic_stats,
        "fixed_chunks": fixed_chunks[:3],  # First 3 chunks as examples
        "semantic_chunks": semantic_chunks[:3],  # First 3 chunks as examples
    }
