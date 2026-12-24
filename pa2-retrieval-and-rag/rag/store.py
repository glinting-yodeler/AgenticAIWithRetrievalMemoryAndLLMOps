"""
rag/store.py
Pipeline integration: loaders, splitters, record manager, vector store.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_classic.indexes import SQLRecordManager, index
from databricks_langchain.embeddings import DatabricksEmbeddings
from langchain_postgres import PGVector
from langchain_community.document_loaders import PyPDFLoader

from utils.client import PGVECTOR_CONNECTION_STRING

load_dotenv()


# ---------------------------------------------------------------------------
# Given code -- look at course repo
# ---------------------------------------------------------------------------


def make_record_manager(namespace: str, db_url: str | None = None) -> SQLRecordManager:
    """Creates SQLRecordManager + schema. Provided -- do not modify."""
    # Look at course repo
    db_url = db_url or PGVECTOR_CONNECTION_STRING
    record_manager = SQLRecordManager(
        namespace=namespace,
        db_url=db_url,
    )
    record_manager.create_schema()
    return record_manager


def make_vectorstore(
    collection_name: str,
    embeddings: DatabricksEmbeddings | None = None,
) -> PGVector:
    """Creates PGVector collection. Provided -- do not modify."""
    # Look at course repo
    embeddings = embeddings or get_embeddings()

    return PGVector(
        embeddings=embeddings,
        collection_name=collection_name,
        connection=PGVECTOR_CONNECTION_STRING,
        use_jsonb=True,
    )


def get_embeddings() -> DatabricksEmbeddings:
    """Read EMBEDDINGS env var, fall back to 'databricks-gte-large-en'."""
    # Look at course repo
    endpoint = os.getenv("EMBEDDINGS", "databricks-gte-large-en")
    return DatabricksEmbeddings(endpoint=endpoint)


def _ensure_ivfflat_index(vectorstore: PGVector) -> None:
    """Create IVFFlat index if it does not already exist."""
    import psycopg

    conn = psycopg.connect(PGVECTOR_CONNECTION_STRING.replace("+psycopg", ""))
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT indexname FROM pg_indexes
                WHERE tablename = 'langchain_pg_embedding' AND indexname = %s
                """,
                (f"{vectorstore.collection_name}_ivfflat",),
            )
            if cur.fetchone() is None:
                cur.execute(
                    """
                    ALTER TABLE langchain_pg_embedding
                    ALTER COLUMN embedding TYPE vector(1024);
                    """
                )
                cur.execute(
                    f"""
                    CREATE INDEX IF NOT EXISTS {vectorstore.collection_name}_ivfflat
                    ON langchain_pg_embedding
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100);
                    """
                )
                conn.commit()
    finally:
        conn.close()

def file_hash(path: str) -> str:
    """16-char hex SHA-256 prefix of file bytes (rename-resilient source ID)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:16]

# ---------------------------------------------------------------------------
# Task 2.3 functions -- implement these
# ---------------------------------------------------------------------------


def make_chunk_id(source: str, page: int, chunk_index: int) -> str:
    """16-char hex SHA-256 prefix of (source, page, chunk_index)."""
    # Concatenate source, page, and chunk_index with a separator
    # Encode the result to bytes
    # Hash with SHA-256 hashlib.sha256()
    # Return first 16 hex characters
    raw = f"{source}|{page}|{chunk_index}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def load_corpus(corpus_dir: str) -> list[Document]:
    """Load every PDF via PyPDFLoader, stamp 4-field metadata.

    Metadata fields: source, page, doc_type, file_hash.
    """
    # Collect all PDF paths from corpus_dir (sorted)
    # Each PDF: compute file_hash, load via PyPDFLoader
    # Each page: stamp metadata with source (filename), page number, doc_type, file_hash
    # Return flat list of Documents
    corpus_path = Path(corpus_dir)
    pdf_paths = sorted(corpus_path.glob("*.pdf"))

    documents: list[Document] = []

    for pdf_path in pdf_paths:
        pdf_hash = file_hash(str(pdf_path))
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()

        for page_doc in pages:
            page_number = int(page_doc.metadata.get("page", 0))

            page_doc.metadata = {
                "source": pdf_path.name,
                "page": page_number,
                "doc_type": "pdf",
                "file_hash": pdf_hash,
            }

            documents.append(page_doc)

    return documents

def build_store(
    documents: list[Document],
    *,
    embeddings: DatabricksEmbeddings,
    collection_name: str = "baseline",
    chunk_size: int = 250,
    splitter=None,
) -> None:
    """Chunk documents, index via the record manager.

    Uses cleanup="incremental" and source_id_key="file_hash" for
    idempotent ingestion. Ensures an IVFFlat index on the collection.
    """
    # Step 1: Default splitter to RecursiveTextSplitter(chunk_size) if None
    # Step 2: Split all documents into chunks via the splitter
    # Step 3: Stamp each chunk with a deterministic id (from make_chunk_id) and chunk_index
    # Step 4: Create a PGVector collection via make_vectorstore
    # Step 5: Create a record manager via make_record_manager
    # Step 6: Index chunks via langchain_classic.indexes.index (incremental, source_id_key=file_hash)
    # Step 7: Create IVFFlat index on the collection
    from rag.splitter import RecursiveTextSplitter

    if splitter is None:
        splitter = RecursiveTextSplitter(chunk_size=chunk_size, chunk_overlap=0)

    chunks = splitter.split_documents(documents)

    for chunk in chunks:
        source = str(chunk.metadata.get("source", "unknown"))
        page = int(chunk.metadata.get("page", 0))
        chunk_index = int(chunk.metadata.get("chunk_index", 0))

        chunk.metadata["chunk_index"] = chunk_index
        chunk.metadata["id"] = make_chunk_id(source, page, chunk_index)

    vectorstore = make_vectorstore(
        collection_name=collection_name,
        embeddings=embeddings,
    )

    record_manager = make_record_manager(
        namespace=f"pgvector/{collection_name}",
        db_url=PGVECTOR_CONNECTION_STRING,
    )

    index(
        chunks,
        record_manager,
        vectorstore,
        cleanup="incremental",
        source_id_key="file_hash",
    )

    _ensure_ivfflat_index(vectorstore)
