"""Review-App-compatible models-from-code adapter for Bonus B.

Part 2 deliberately serves the bare LangGraph state. Agent Framework's Review
App requires a standard chat response, so this file rebuilds the identical graph
and exposes only its final answer through MLflow's ChatAgent interface.
"""

from __future__ import annotations

import os
from uuid import uuid4

import mlflow
from databricks.sdk import WorkspaceClient
from databricks_langchain import ChatDatabricks, DatabricksVectorSearch
from mlflow.pyfunc import ChatAgent
from mlflow.types.agent import (
    ChatAgentMessage,
    ChatAgentResponse,
    ChatContext,
)

from agent.graph import build_graph, load_mcp_tools
from rag.store import CITATION_COLUMNS, TEXT_COLUMN

REQUIRED_ENV_VARS = (
    "DATABRICKS_MODEL",
    "EMBEDDINGS_ENDPOINT",
    "VECTOR_SEARCH_ENDPOINT",
    "VECTOR_SEARCH_INDEX",
)

missing = [name for name in REQUIRED_ENV_VARS if not os.environ.get(name)]
if missing:
    raise OSError(
        "Missing required environment variables: "
        f"{', '.join(missing)}. Configure them in the Agent Framework "
        "deployment environment."
    )

# Do not read DATABRICKS_HOST or DATABRICKS_TOKEN here. Agent Framework gives
# this endpoint a short-lived workload identity for the resources declared
# when the model is logged. Databricks-native clients discover that identity
# automatically in Model Serving and still use the normal host/token locally.
workspace_client = WorkspaceClient()
llm = ChatDatabricks(
    endpoint=os.environ["DATABRICKS_MODEL"],
    workspace_client=workspace_client,
    temperature=0,
)
vector_store = DatabricksVectorSearch(
    index_name=os.environ["VECTOR_SEARCH_INDEX"],
    endpoint=os.environ["VECTOR_SEARCH_ENDPOINT"],
    columns=[TEXT_COLUMN, *CITATION_COLUMNS],
    workspace_client=workspace_client,
)
retriever = vector_store.as_retriever(search_kwargs={"k": 4})
tools = load_mcp_tools()
graph = build_graph(llm=llm, retriever=retriever, tools=tools)


class DocumentAnalystChatAgent(ChatAgent):
    """Adapt the graph's internal state to the standard MLflow chat contract."""

    def predict(
        self,
        messages: list[ChatAgentMessage],
        context: ChatContext | None = None,
        custom_inputs: dict | None = None,
    ) -> ChatAgentResponse:
        graph_messages = [
            {"role": message.role, "content": message.content or ""}
            for message in messages
        ]
        result = graph.invoke(
            {"messages": graph_messages},
            config={"recursion_limit": 30},
        )
        answer = result.get("final_answer")
        if not answer:
            returned_messages = result.get("messages", [])
            if returned_messages:
                answer = getattr(returned_messages[-1], "content", "")
        if not answer:
            answer = "The Document Analyst returned no answer."

        return ChatAgentResponse(
            messages=[
                ChatAgentMessage(
                    role="assistant",
                    content=str(answer),
                    id=str(uuid4()),
                )
            ],
            finish_reason="stop",
        )


mlflow.models.set_model(DocumentAnalystChatAgent())
