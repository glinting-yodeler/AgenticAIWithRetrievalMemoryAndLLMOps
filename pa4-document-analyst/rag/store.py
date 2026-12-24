"""Vector Search retriever factory (Task 1.4 support / rag/store.py).

TODO: Implement `get_retriever(k=4)` that returns a LangChain retriever over the
Databricks Vector Search index built by `ingest.py`, using
`DatabricksVectorSearch` from `databricks_langchain`. Read endpoint/index names
from config.get_settings(). This exact retriever is reused by the deployed model.
"""

from __future__ import annotations

from config import get_settings

TEXT_COLUMN = "chunk_to_retrieve"
CITATION_COLUMNS = ["chunk_id", "source", "page"]


def get_vector_store():
    from databricks_langchain import DatabricksVectorSearch

    settings = get_settings()
    if not settings["vs_endpoint"]:
        raise OSError(
            "Missing required environment variable: VECTOR_SEARCH_ENDPOINT. "
            "Set it to the STANDARD endpoint created in Task 0.3."
        )
    if not settings["vs_index"]:
        raise OSError(
            "Missing required environment variable: VECTOR_SEARCH_INDEX. "
            "Set it to the fully-qualified Delta Sync index from Task 0.3."
        )

    # Authentication is read from DATABRICKS_HOST/DATABRICKS_TOKEN by the
    # Databricks integration. The endpoint is validated above because it is
    # required to provision/operate the managed index, while the LangChain
    # wrapper resolves the serving URL from the fully-qualified index name.
    return DatabricksVectorSearch(
        index_name=settings["vs_index"],
        columns=[TEXT_COLUMN, *CITATION_COLUMNS],
    )
    raise NotImplementedError("Task 1.4: return a DatabricksVectorSearch handle")


def get_retriever(k: int = 4):
    if k < 1:
        raise ValueError("k must be at least 1")
    return get_vector_store().as_retriever(search_kwargs={"k": k})
    raise NotImplementedError("Task 1.4: return a top-k retriever over the index")
