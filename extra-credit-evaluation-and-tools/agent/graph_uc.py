"""PA4 graph variant backed by governed Unity Catalog functions.

The module is import-safe: clients, the UC toolkit, and the graph are created
only when their corresponding factory functions are called.
"""

# ruff: noqa: E402

from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
try:
    sys.path.remove(str(_REPOSITORY_ROOT))
except ValueError:
    pass
sys.path.insert(0, str(_REPOSITORY_ROOT))

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from agent.graph import _run_awaitable, _tool_result_text
from agent.planner import make_planner
from agent.rag_agent import make_rag_agent
from agent.state import AnalystState
from agent.supervisor import MCP, RAG, SYNTH, route_from_supervisor
from agent.synthesizer import make_synthesizer

UC_FUNCTION_NAMES = (
    "cs4603.default.growth_rate",
    "cs4603.default.percentage_change",
    "cs4603.default.compare_values",
    "cs4603.default.to_billions",
)

UC_SUPERVISOR_PROMPT = """You route one plan step to a specialist.
Return exactly one label and nothing else:
- rag_agent: the step needs a fact looked up in the annual report
- mcp_tools: the step needs a deterministic calculation using a governed
  Unity Catalog function

A calculation that uses a fact from an earlier step belongs to mcp_tools.
"""

UC_TOOL_STEP_PROMPT = """You are the governed calculation specialist.
Use prior step results when the current calculation depends on a retrieved
number. Select and call exactly one available Unity Catalog function. Do not
perform arithmetic yourself and do not answer without a tool call. Supply
rates as decimals when requested (for example, 0.08 represents 8%).
Keep a retrieved monetary value in its stated unit when supplying tool
arguments; the scalar result then has that same monetary unit.
"""


def load_uc_tools(workspace_client=None):
    """Return LangChain tools for exactly the four Part 1 UC functions."""

    from databricks_langchain import UCFunctionToolkit
    from unitycatalog.ai.core.databricks import DatabricksFunctionClient

    function_client = (
        DatabricksFunctionClient(client=workspace_client)
        if workspace_client is not None
        else None
    )
    kwargs = {"function_names": list(UC_FUNCTION_NAMES)}
    if function_client is not None:
        kwargs["client"] = function_client
    toolkit = UCFunctionToolkit(**kwargs)
    tools = list(toolkit.tools)
    if len(tools) != len(UC_FUNCTION_NAMES):
        raise RuntimeError(
            f"Expected {len(UC_FUNCTION_NAMES)} UC tools, discovered {len(tools)}"
        )
    return tools


def _message_text(message) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ).strip()
    return str(content or "").strip()


def _fallback_route(step: str) -> str:
    calculation_terms = (
        "calculate",
        "compute",
        "percentage",
        "percent",
        "growth",
        "compare",
        "difference",
        "convert",
        "increase",
        "decrease",
        "project",
        "multiply",
        "divide",
    )
    return MCP if any(term in step.lower() for term in calculation_terms) else RAG


def make_uc_supervisor(llm):
    """Create a supervisor with the original route labels and UC wording."""

    def supervisor(state: AnalystState) -> dict:
        plan = state.get("plan", [])
        index = state.get("current_step_index", 0)
        if index >= len(plan):
            return {"next_agent": SYNTH}

        current_step = plan[index]
        prior = "\n".join(
            f"Step {i + 1}: {result}"
            for i, result in enumerate(state.get("step_results", []))
        )
        response = llm.invoke(
            [
                SystemMessage(content=UC_SUPERVISOR_PROMPT),
                HumanMessage(
                    content=(
                        f"Current step: {current_step}\n"
                        f"Prior results (context only):\n{prior or 'None'}"
                    )
                ),
            ]
        )
        decision = _message_text(response).lower().replace("-", "_")
        if MCP in decision or decision in {"tools", "calculation", "math"}:
            route = MCP
        elif RAG in decision or decision in {"rag", "retrieval", "document"}:
            route = RAG
        else:
            route = _fallback_route(current_step)
        return {"next_agent": route}

    return supervisor


def make_uc_tools_node(tools, llm):
    """Create the original calculation node using UC-backed LangChain tools."""

    tool_list = list(tools)
    tool_map = {
        getattr(tool, "name", getattr(tool, "__name__", "")): tool
        for tool in tool_list
    }
    llm_with_tools = llm.bind_tools(tool_list)

    def uc_tools(state: AnalystState) -> dict:
        index = state.get("current_step_index", 0)
        plan = state.get("plan", [])
        if index >= len(plan):
            return {}
        current_step = plan[index]
        prior = "\n".join(
            f"Step {i + 1}: {value}"
            for i, value in enumerate(state.get("step_results", []))
        )

        try:
            response = llm_with_tools.invoke(
                [
                    SystemMessage(content=UC_TOOL_STEP_PROMPT),
                    HumanMessage(
                        content=(
                            f"Current step: {current_step}\n"
                            f"Prior step results:\n{prior or 'None'}"
                        )
                    ),
                ]
            )
            tool_calls = getattr(response, "tool_calls", None) or []
            if not tool_calls:
                detail = _message_text(response)
                result = "calculation error: the model did not call a UC function"
                if detail:
                    result += f" ({detail})"
            else:
                tool_call = tool_calls[0]
                name = tool_call.get("name", "")
                arguments = tool_call.get("args", {})
                tool = tool_map.get(name)
                if tool is None:
                    raise ValueError(f"Unknown UC function tool requested: {name!r}")
                if hasattr(tool, "ainvoke") and inspect.iscoroutinefunction(tool.ainvoke):
                    raw_result = _run_awaitable(tool.ainvoke(arguments))
                else:
                    raw_result = tool.invoke(arguments)
                result = (
                    f"UC function {name}; arguments={arguments}; "
                    f"result={_tool_result_text(raw_result)}"
                )
        except Exception as exc:
            result = f"calculation error: {exc}"

        completed = list(state.get("step_results", []))
        completed.append(result)
        return {"step_results": completed, "current_step_index": index + 1}

    return uc_tools


def _default_dependencies():
    """Create clients lazily for local runs and automatic serving auth."""

    from databricks.sdk import WorkspaceClient
    from databricks_langchain import ChatDatabricks, DatabricksVectorSearch

    profile = os.environ.get("DATABRICKS_CONFIG_PROFILE")
    workspace = WorkspaceClient(profile=profile) if profile else WorkspaceClient()
    llm_endpoint = os.environ.get("EC_LLM_ENDPOINT") or os.environ.get(
        "DATABRICKS_MODEL"
    )
    vs_endpoint = os.environ.get("EC_VECTOR_SEARCH_ENDPOINT") or os.environ.get(
        "VECTOR_SEARCH_ENDPOINT"
    )
    vs_index = os.environ.get("EC_VECTOR_SEARCH_INDEX") or os.environ.get(
        "VECTOR_SEARCH_INDEX"
    )
    missing = [
        name
        for name, value in (
            ("EC_LLM_ENDPOINT", llm_endpoint),
            ("EC_VECTOR_SEARCH_ENDPOINT", vs_endpoint),
            ("EC_VECTOR_SEARCH_INDEX", vs_index),
        )
        if not value
    ]
    if missing:
        raise OSError(f"Missing required configuration: {', '.join(missing)}")

    llm = ChatDatabricks(
        endpoint=llm_endpoint,
        workspace_client=workspace,
        temperature=0.0,
    )
    vector_client_args = None
    if workspace.config.auth_type not in {
        "model_serving_user_credentials",
        "pat",
        "oauth-m2m",
    }:
        authorization = workspace.config.authenticate().get("Authorization", "")
        prefix = "Bearer "
        if not authorization.startswith(prefix):
            raise OSError("Databricks authentication did not provide a bearer credential")
        vector_client_args = {
            "workspace_url": workspace.config.host,
            "personal_access_token": authorization[len(prefix) :],
        }
    vector_store = DatabricksVectorSearch(
        index_name=vs_index,
        endpoint=vs_endpoint,
        columns=["chunk_to_retrieve", "chunk_id", "source", "page"],
        workspace_client=workspace,
        client_args=vector_client_args,
    )
    return llm, vector_store.as_retriever(search_kwargs={"k": 4}), workspace


def build_uc_graph(llm=None, retriever=None, tools=None, workspace_client=None):
    """Compile the PA4 graph with UC functions as the only tool backend."""

    if llm is None or retriever is None:
        default_llm, default_retriever, default_workspace = _default_dependencies()
        llm = llm or default_llm
        retriever = retriever or default_retriever
        workspace_client = workspace_client or default_workspace
    if tools is None:
        tools = load_uc_tools(workspace_client=workspace_client)

    builder = StateGraph(AnalystState)
    builder.add_node("planner", make_planner(llm))
    builder.add_node("supervisor", make_uc_supervisor(llm))
    builder.add_node(RAG, make_rag_agent(retriever, llm))
    builder.add_node(MCP, make_uc_tools_node(tools, llm))
    builder.add_node(SYNTH, make_synthesizer(llm))

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {RAG: RAG, MCP: MCP, SYNTH: SYNTH},
    )
    builder.add_edge(RAG, "supervisor")
    builder.add_edge(MCP, "supervisor")
    builder.add_edge(SYNTH, END)
    return builder.compile()
