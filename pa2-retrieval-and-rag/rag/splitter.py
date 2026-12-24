"""
rag/splitter.py
Two text splitters: recursive (syntax-based) and semantic (embedding-based).
"""

from __future__ import annotations

import re
from typing import Protocol

import nltk
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.utils.math import cosine_similarity


class BaseSplitter(Protocol):
    """Protocol for text splitters."""

    def split_text(self, text: str) -> list[str]: ...

    def split_documents(self, docs: list[Document]) -> list[Document]: ...


class RecursiveTextSplitter:
    """Recursive text splitter that tries larger units first, falls back to smaller.

    Tries separators in order (``\\n\\n``, ``\\n``, ``" "``, ``""``).  When a
    chunk exceeds ``chunk_size`` after splitting with one separator, it recurses
    on the oversized chunk with the *next* separator.  Base case: character-level
    split when no separators remain.
    """

    def __init__(
        self,
        chunk_size: int = 250,
        chunk_overlap: int = 0,
        separators: list[str] | None = None,
    ):
        # Store chunk_size, chunk_overlap, and separators (default to ["\n\n", "\n", " ", ""])
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", " ", ""]

    def split_text(self, text: str) -> list[str]:
        """Split *text* recursively using the separator list."""
        # Delegate to _split_recursive with self.separators
        if not text:
            return []
        return self._split_recursive(text.strip(), self.separators)

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        # Base case: if text fits in chunk_size, return as single-element list
        if len(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []

        # Extract current separator and remaining separators
        if not separators:
            return self._split_by_chars(text)

        separator = separators[0]
        remaining = separators[1:]

        # If separator is empty string, fall back to character-level split
        if separator == "":
            return self._split_by_chars(text)

        # Split text by current separator
        pieces = text.split(separator)

        # Each piece that exceeds chunk_size gets recursed with next separator
        chunks: list[str] = []
        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue

            if len(piece) <= self.chunk_size:
                chunks.append(piece)
            else:
                chunks.extend(self._split_recursive(piece, remaining))

        # Merge adjacent small chunks via _merge_chunks
        return self._merge_chunks(chunks)

    def _split_by_chars(self, text: str) -> list[str]:
        """Character-level split: base case when no separators remain."""
        # Walk through text in chunk_size steps
        # Account for chunk_overlap when advancing
        chunks: list[str] = []
        step = self.chunk_size - self.chunk_overlap
        start = 0

        while start < len(text):
            chunk = text[start : start + self.chunk_size].strip()
            if chunk:
                chunks.append(chunk)
            start += step

        return chunks

    def _merge_chunks(self, chunks: list[str]) -> list[str]:
        """Merge small adjacent chunks up to ``chunk_size``."""
        # Start with first chunk as current
        # Each subsequent chunk: if combined with current stays under chunk_size, merge
        # Otherwise, finalize current and start new
        merged: list[str] = []
        current = ""

        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue

            if not current:
                current = chunk
            elif len(current) + 1 + len(chunk) <= self.chunk_size:
                current = f"{current} {chunk}"
            else:
                merged.append(current)
                current = chunk

        if current:
            merged.append(current)

        return merged

    def split_documents(self, docs: list[Document]) -> list[Document]:
        """Split each document, preserving parent metadata."""
        # Each input document produces one or more output Documents
        # Copy parent metadata, add chunk_index field
        split_docs: list[Document] = []

        for doc in docs:
            chunks = self.split_text(doc.page_content)
            for i, chunk in enumerate(chunks):
                metadata = dict(doc.metadata)
                metadata["chunk_index"] = i
                split_docs.append(Document(page_content=chunk, metadata=metadata))

        return split_docs


class SemanticSplitter:
    """Semantic splitter that groups sentences by meaning.

    Embeds each sentence, computes cosine distance between consecutive
    sentences, and breaks where the distance exceeds ``distance_threshold``
    (indicating a topic shift).  ``buffer_size`` controls how many consecutive
    distances are averaged before deciding to split (smoothing).
    """

    def __init__(
        self,
        embeddings: Embeddings,
        distance_threshold: float = 0.5,
        buffer_size: int = 1,
    ):
        # Store embeddings, distance_threshold, and buffer_size
        if buffer_size <= 0:
            raise ValueError("buffer_size must be positive")

        self.embeddings = embeddings
        self.distance_threshold = distance_threshold
        self.buffer_size = buffer_size

    def split_text(self, text: str) -> list[str]:
        """Split *text* by semantic boundaries between sentences."""
        # Tokenize text into sentences via nltk.sent_tokenize
        # Embed all sentences via embeddings.embed_documents
        # Compute pairwise distances via _pairwise_distances
        # Find split points via _find_splits
        # Group sentences via _group_sentences
        if not text:
            return []

        try:
            sentences = nltk.sent_tokenize(text)
        except LookupError:
            nltk.download("punkt")
            sentences = nltk.sent_tokenize(text)

        sentences = [sentence.strip() for sentence in sentences if sentence.strip()]

        if len(sentences) <= 1:
            return sentences

        vectors = self.embeddings.embed_documents(sentences)
        distances = self._pairwise_distances(vectors)
        split_indices = self._find_splits(distances)
        return self._group_sentences(sentences, split_indices)

    def _pairwise_distances(self, vectors: list[list[float]]) -> list[float]:
        """Cosine distance between consecutive sentence embeddings."""
        # Each adjacent pair: compute cosine similarity via langchain cosine_similarity
        # Convert to distance (1 - similarity)
        distances: list[float] = []

        for i in range(len(vectors) - 1):
            similarity = cosine_similarity([vectors[i]], [vectors[i + 1]])[0][0]
            distances.append(1 - similarity)

        return distances

    def _find_splits(self, distances: list[float]) -> list[int]:
        """Find sentence indices where semantic distance exceeds threshold.

        Uses a rolling average over ``buffer_size`` distances for smoothing.
        """
        # Maintain a sliding window of distances
        # When rolling average exceeds distance_threshold, mark split point
        # Clear buffer after each split
        split_indices: list[int] = []
        window: list[float] = []

        for i, distance in enumerate(distances):
            window.append(distance)

            if len(window) > self.buffer_size:
                window.pop(0)

            if len(window) == self.buffer_size:
                avg_distance = sum(window) / len(window)

                if avg_distance > self.distance_threshold:
                    split_indices.append(i + 1)
                    window = []

        return split_indices

    def _group_sentences(
        self, sentences: list[str], split_indices: list[int]
    ) -> list[str]:
        """Group sentences into chunks using the split points."""
        # Group sentences from start to each split index
        # Join each group with spaces
        chunks: list[str] = []
        start = 0

        for split_index in split_indices:
            chunk = " ".join(sentences[start:split_index]).strip()
            if chunk:
                chunks.append(chunk)
            start = split_index

        final_chunk = " ".join(sentences[start:]).strip()
        if final_chunk:
            chunks.append(final_chunk)

        return chunks

    def split_documents(self, docs: list[Document]) -> list[Document]:
        """Split each document, preserving parent metadata."""
        # Each input document produces one or more output Documents
        # Copy parent metadata, add chunk_index field
        split_docs: list[Document] = []

        for doc in docs:
            chunks = self.split_text(doc.page_content)
            for i, chunk in enumerate(chunks):
                metadata = dict(doc.metadata)
                metadata["chunk_index"] = i
                split_docs.append(Document(page_content=chunk, metadata=metadata))

        return split_docs