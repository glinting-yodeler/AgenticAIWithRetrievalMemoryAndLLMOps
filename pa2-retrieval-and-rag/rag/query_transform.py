"""Multi-Query retrieval with LLM-based query expansion.

Expands a single user query into N semantically-different variants using
an LLM, runs each variant through the base retriever, then fuses via
Reciprocal Rank Fusion (RRF).

* MultiQueryRetriever: wraps a base retriever with LLM query
  expansion + RRF fusion.
* QueryList: Pydantic model for structured LLM output.
* parse_queries_output: extracts query list from LLM response.
* make_query_gen: builds the LCEL sub-chain for query expansion.
* QUERY_EXPANSION_SYSTEM / QUERY_EXPANSION_HUMAN: inline
  prompt templates (no YAML, course repo pattern).
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field


logger = logging.getLogger(__name__)


QUERY_EXPANSION_SYSTEM: str = (
    "You generate alternative retrieval queries for a RAG system. "
    "Return concise, semantically different search queries that preserve "
    "the user's intent and improve recall."
)

QUERY_EXPANSION_HUMAN: str = (
    "Original question: {question}\n"
    "Generate {num_variants} alternative search queries."
)


class QueryList(BaseModel):
    """Structured output for query expansion."""

    queries: list[str] = Field(description="List of alternative search queries")


def parse_queries_output(message: Any) -> list[str]:
    """Extract query list from the LLM response.

    Handles both structured (QueryList) and unstructured responses.
    """
    # If message has "queries" attribute, return as list
    # If message is dict with "queries" key, return as list
    # Otherwise, try to parse content as JSON (list or dict with "queries")
    # Last resort: split content on newlines, strip whitespace
    if hasattr(message, "queries"):
        return list(message.queries)

    if isinstance(message, dict) and "queries" in message:
        return list(message["queries"])

    content = getattr(message, "content", message)
    if not isinstance(content, str):
        return []

    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict) and "queries" in parsed:
            return list(parsed["queries"])
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    except json.JSONDecodeError:
        pass

    return [line.strip("- ").strip() for line in content.splitlines() if line.strip()]


def make_query_gen(llm: Runnable, prompt: ChatPromptTemplate) -> Runnable:
    """Build the LCEL sub-chain for query expansion.

    Args:
        llm: Chat model (e.g. get_chat_client().llm).
        prompt: ChatPromptTemplate with {question} and
            {num_variants} placeholders.

    Returns:
        A Runnable that takes a dict {"question": str, "num_variants": int}
        and returns list[str].
    """
    # Compose: prompt, llm.with_structured_output(QueryList) and parse_queries_output
    return prompt | llm.with_structured_output(QueryList) | parse_queries_output


def reciprocal_rank_fusion(
    results: list[list[Document]],
    k: int = 60,
) -> list[Document]:
    """Fuse multiple ranked document lists using Reciprocal Rank Fusion.

    RRF formula: score(d) = sum(1 / (rank_in_list + k)) across all lists.

    Higher k -> more uniform weighting across ranks
    Lower k -> top ranks dominate

    Args:
        results: List of ranked document lists.  Each inner list is
            assumed to be sorted by relevance (rank 0 = most relevant).
        k: RRF smoothing constant (default 60, from the original paper).

    Returns:
        Fused list of Document objects, sorted by fused score.
    """
    # Track cumulative RRF scores per document id
    # Each document must have metadata["id"] (stamped by make_chunk_id)
    # Score += 1 / (rank + k) for each occurrence across all lists
    # Sort documents by descending fused score
    scores: dict[str, float] = {}
    documents: dict[str, Document] = {}

    for ranked_docs in results:
        for rank, doc in enumerate(ranked_docs):
            if "id" not in doc.metadata:
                raise ValueError(
                    "Document metadata['id'] is required for reciprocal_rank_fusion; "
                    "stamp it with make_chunk_id() in build_store()."
                )
            doc_id = doc.metadata["id"]
            documents[doc_id] = doc
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (rank + k))

    return [
        documents[doc_id]
        for doc_id, _score in sorted(
            scores.items(), key=lambda item: item[1], reverse=True
        )
    ]


class MultiQueryRetriever(BaseRetriever):
    """Multi-Query retriever with LLM-based query expansion.

    Expands a single query into N variants via an LLM, runs each
    variant through the base retriever (batch), then fuses via
    reciprocal_rank_fusion.

    Args:
        base_retriever: The retriever to wrap (e.g. native hybrid).
        llm: Chat model for query expansion.
        num_variants: Number of alternative queries to generate (default 3).
        include_original: If True, also search with the user's
            literal query (default True).
        rrf_k: RRF smoothing constant (default 60).
    """

    base_retriever: BaseRetriever
    llm: Any
    num_variants: int = 3
    include_original: bool = True
    rrf_k: int = 60
    top_k: int = 4
    query_gen: Any = None

    def model_post_init(self, __context: Any) -> None:
        """Build the query expansion chain after construction."""
        # Create ChatPromptTemplate with QUERY_EXPANSION_SYSTEM + QUERY_EXPANSION_HUMAN
        # Build query_gen via make_query_gen(self.llm, prompt)
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", QUERY_EXPANSION_SYSTEM),
                ("human", QUERY_EXPANSION_HUMAN),
            ]
        )
        self.query_gen = make_query_gen(self.llm, prompt)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Any = None,
    ) -> list[Document]:
        """Expand query -> batch retrieve -> RRF fusion."""
        # Invoke query_gen with question and num_variants
        # Build queries list (original + variants if include_original)
        # Batch retrieve from base_retriever with all queries
        # Fuse results via reciprocal_rank_fusion
        variants = self.query_gen.invoke(
            {"question": query, "num_variants": self.num_variants}
        )
        queries = ([query] if self.include_original else []) + list(variants)
        queries = list(dict.fromkeys(q for q in queries if q))
        results = self.base_retriever.batch(queries)
        fused = reciprocal_rank_fusion(results, k=self.rrf_k)
        return fused[: self.top_k]
