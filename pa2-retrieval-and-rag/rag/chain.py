"""LCEL RAG chain with RunnableBranch refusal guard."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    Runnable,
    RunnableBranch,
    RunnableLambda,
    RunnablePassthrough,
)
from langchain_postgres import PGVector as LangchainPGVector

from langchain_community.utils.math import cosine_similarity

from rag.store import get_embeddings
from utils.client import PGVECTOR_CONNECTION_STRING, get_chat_llm

logger = logging.getLogger(__name__)


REFUSAL_STRING: str = "I cannot answer this from the provided documents."

SYSTEM_PROMPT: str = (
    "You are a retrieval-augmented assistant for the CS4603 PA2 corpus.\n"
    "Answer only from the provided context. If the answer is not in the "
    f"context, say exactly: {REFUSAL_STRING}\n"
    "Use concise prose and include numbered citations like [1] for claims "
    "grounded in the context."
)


def format_docs(docs: list[Document]) -> str:
    """Format retrieved documents into a single context string with citations.

    Each chunk is rendered as::

        [1] [source: honda_10k.pdf, page 5]
        <page_content>

        [2] [source: honda_10k.pdf, page 6]
        <page_content>

    Pages are displayed 1-indexed (the metadata page is 0-indexed for
    PyPDFLoader output).  Returns "(no context retrieved)" for an empty
    list.
    """
    # If docs is empty, return "(no context retrieved)"
    # Each document: extract source and page from metadata
    # Format as "[N] [source: filename, page X]" header + page_content
    # Join all formatted chunks with double newline
    if not docs:
        return "(no context retrieved)"

    formatted: list[str] = []
    for i, doc in enumerate(docs, start=1):
        source = str(doc.metadata.get("source", "unknown"))
        page = int(doc.metadata.get("page", 0)) + 1
        formatted.append(
            f"[{i}] [source: {source}, page {page}]\n{doc.page_content}"
        )
    return "\n\n".join(formatted)


def filter_docs_by_similarity(
    query: str,
    docs: list[Document],
    embeddings: Any,
    threshold: float = 0.3,
) -> list[Document]:
    """Filter documents by cosine similarity to the query.

    Embeds the query and each document chunk, computes cosine
    similarity, and drops chunks below the threshold.

    Args:
        query: The user's query string.
        docs: Retrieved documents.
        embeddings: Embeddings instance (e.g. ``DatabricksEmbeddings``).
        threshold: Minimum cosine similarity to keep a document.

    Returns:
        Filtered list of documents.
    """
    # Embed the query via embeddings.embed_query(query)
    # Embed all docs via embeddings.embed_documents([doc.page_content for doc in docs])
    # Compute cosine_similarity between query embedding and doc embeddings
    # Return only docs where similarity >= threshold
    if not docs:
        return []

    query_embedding = embeddings.embed_query(query)
    doc_embeddings = embeddings.embed_documents([doc.page_content for doc in docs])
    similarities = cosine_similarity([query_embedding], doc_embeddings)[0]
    return [
        doc
        for doc, similarity in zip(docs, similarities)
        if float(similarity) >= threshold
    ]


def _retrieve_and_format(
    query: str, retriever: Any, embeddings: Any, score_threshold: float
) -> dict[str, Any]:
    """Pre-step: retrieve docs, filter by similarity, produce dict for RunnableBranch."""
    # Invoke retriever with query to get documents
    # Filter docs via filter_docs_by_similarity(query, docs, embeddings, score_threshold)
    # Return dict with keys: "question", "docs", "context" (via format_docs)
    docs = retriever.invoke(query)
    filtered_docs = filter_docs_by_similarity(query, docs, embeddings, score_threshold)
    return {
        "question": query,
        "docs": filtered_docs,
        "context": format_docs(filtered_docs),
    }


def build_rag_chain(
    store: Any,
    *,
    k: int = 4,
    chat_client: Any = None,
    history: list[dict[str, Any]] | None = None,
    score_threshold: float = 0.3,
) -> Runnable:
    """Build the LCEL RAG chain with a RunnableBranch refusal guard.

    Flow: retrieve -> filter by similarity -> check if empty -> refusal OR prompt -> LLM -> parse

    Args:
        store: The pgvector store (LangchainPGVector instance).
        k: Number of docs to retrieve.
        chat_client: Unused (present for API symmetry).
        history: Optional prior-turn message dicts (OpenAI format).
        score_threshold: Minimum cosine similarity [0, 1] for a document
            to be considered relevant.

    Returns:
        A LangChain Runnable that takes a question string and returns
        the answer string.
    """
    # Create retriever from the pgvector store with search_kwargs={"k": k}
    # Get embeddings via get_embeddings()
    # Instantiate LLM via get_chat_llm()
    # Build rag_prompt with SYSTEM_PROMPT + history placeholder + human context
    # Build default_arm: RunnableLambda (pass through question+context) | prompt | llm | StrOutputParser
    # Build refusal_arm: RunnableLambda returning REFUSAL_STRING
    # Build branched: RunnableLambda (_retrieve_and_format) | RunnableBranch (empty docs -> refusal, else -> default)
    # If history provided, inject it into payload via RunnableLambda
    from chat.client import get_chat_client

    retriever = store.as_retriever(search_kwargs={"k": k})
    embeddings = get_embeddings()
    if chat_client is None:
        llm = get_chat_client().llm
    else:
        llm = getattr(chat_client, "llm", chat_client)

    rag_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("placeholder", "{history}"),
            (
                "human",
                "Context:\n{context}\n\nQuestion: {question}",
            ),
        ]
    )

    default_arm = rag_prompt | llm | StrOutputParser()
    refusal_arm = RunnableLambda(lambda _payload: REFUSAL_STRING)
    retrieve = RunnableLambda(
        lambda question: {
            **_retrieve_and_format(query=question, retriever=retriever, embeddings=embeddings, score_threshold=score_threshold),
            "history": history or [],
        }
    )

    return retrieve | RunnableBranch(
        (lambda payload: len(payload["docs"]) == 0, refusal_arm),
        default_arm,
    )


_DEFAULT_STORE: Any = None
_RAG_CHAINS: dict[tuple[int, float], Runnable] = {}


def get_default_store() -> Any:
    """Return the module-cached baseline pgvector store.

    Builds a LangchainPGVector against the baseline collection (the one
    produced by Part 2.4's build_store).
    Idempotent: re-calls return the same instance.
    """
    # If _DEFAULT_STORE is None: create LangchainPGVector with embeddings, collection_name="baseline"
    # Return _DEFAULT_STORE
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        _DEFAULT_STORE = LangchainPGVector(
            embeddings=get_embeddings(),
            collection_name="baseline",
            connection=PGVECTOR_CONNECTION_STRING,
            use_jsonb=True,
        )
    return _DEFAULT_STORE


def get_rag_chain(k: int = 4, score_threshold: float = 0.3) -> Runnable:
    """Build and return the RAG chain for retrieval width k.

    Lazy-imports get_chat_client from chat.client to break the
    circular dependency (chat.client.ask also imports from rag.chain).

    Args:
        k: Number of docs to retrieve.
        score_threshold: Minimum cosine similarity [0, 1] for a document
            to be considered relevant.
    """
    # Lazy-import get_chat_client from chat.client
    # Call build_rag_chain(get_default_store(), k=k, chat_client=client, history=None, score_threshold=score_threshold)
    # Return the chain
    from chat.client import get_chat_client

    key = (k, score_threshold)
    if key not in _RAG_CHAINS:
        client = get_chat_client()
        _RAG_CHAINS[key] = build_rag_chain(
            get_default_store(),
            k=k,
            chat_client=client,
            history=None,
            score_threshold=score_threshold,
        )
    return _RAG_CHAINS[key]


def answer(
    query: str,
    *,
    k: int = 4,
    history: list[dict[str, Any]] | None = None,
    score_threshold: float = 0.3,
) -> dict[str, Any]:
    """Run a single query through the RAG chain and return the answer + docs.

    Args:
        query: The user's question.
        k: Number of docs to retrieve.
        history: Optional prior-turn message dicts (OpenAI format).
        score_threshold: Minimum cosine similarity [0, 1] for a document
            to be considered relevant.

    Returns:
        A dict with keys "answer" and "docs".
    """
    # Get default store, create retriever, invoke with query
    # Filter docs via filter_docs_by_similarity(query, docs, get_embeddings(), score_threshold)
    # If no docs: return {"answer": REFUSAL_STRING, "docs": []}
    # Otherwise: get chain via get_rag_chain(k, score_threshold), invoke with query, return result
    store = get_default_store()
    retriever = store.as_retriever(search_kwargs={"k": k})
    embeddings = get_embeddings()
    docs = retriever.invoke(query)
    filtered_docs = filter_docs_by_similarity(query, docs, embeddings, score_threshold)

    if not filtered_docs:
        return {"answer": REFUSAL_STRING, "docs": []}

    llm = get_chat_llm() if history is None else None
    if history is not None:
        from chat.client import get_chat_client

        llm = get_chat_client().llm

    rag_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("placeholder", "{history}"),
            (
                "human",
                "Context:\n{context}\n\nQuestion: {question}",
            ),
        ]
    )
    answer_text = (rag_prompt | llm | StrOutputParser()).invoke(
        {
            "question": query,
            "context": format_docs(filtered_docs),
            "history": history or [],
        }
    )
    return {"answer": answer_text, "docs": filtered_docs}
