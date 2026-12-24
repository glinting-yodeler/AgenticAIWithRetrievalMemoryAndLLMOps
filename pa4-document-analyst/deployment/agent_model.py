"""MLflow models-from-code definition (Task 2.1).

TODO: Make this file self-contained so MLflow can serialise it:
  - validate DATABRICKS_HOST/TOKEN/MODEL at import time (clear error if missing),
  - rebuild the graph with production clients (LLM, Vector Search retriever,
    MCP tools),
  - end with `mlflow.models.set_model(graph)`.

Must import cleanly:  python -c "import deployment.agent_model"
"""

from __future__ import annotations

# TODO: import os, mlflow, build_graph, get_chat_llm, get_retriever, load_mcp_tools
# TODO: validate env vars
# TODO: graph = build_graph(...)
# TODO: mlflow.models.set_model(graph)
import os

import mlflow
from langchain_openai import ChatOpenAI

from agent.graph import build_graph, load_mcp_tools
from rag.store import get_retriever

REQUIRED_ENV_VARS = (
    "DATABRICKS_HOST",
    "DATABRICKS_TOKEN",
    "DATABRICKS_MODEL",
    "EMBEDDINGS_ENDPOINT",
    "VECTOR_SEARCH_ENDPOINT",
    "VECTOR_SEARCH_INDEX",
)

missing = [name for name in REQUIRED_ENV_VARS if not os.environ.get(name)]
if missing:
    raise OSError(
        "Missing required environment variables: "
        f"{', '.join(missing)}. Configure them locally in .env or attach the "
        "cs4603-deploy secret references and Vector Search settings to the "
        "serving endpoint."
    )

host = os.environ["DATABRICKS_HOST"].rstrip("/")
llm = ChatOpenAI(
    model=os.environ["DATABRICKS_MODEL"],
    api_key=os.environ["DATABRICKS_TOKEN"],
    base_url=f"{host}/serving-endpoints",
    temperature=0,
)

# Construct every runtime dependency here. MLflow re-executes this file inside
# the serving container, where no objects from the local Python process exist.
retriever = get_retriever(k=4)
tools = load_mcp_tools()
graph = build_graph(llm=llm, retriever=retriever, tools=tools)

mlflow.models.set_model(graph)
