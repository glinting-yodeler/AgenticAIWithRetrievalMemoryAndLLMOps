"""Full Document Analyst graph (Tasks 1.5 + 1.7).

TODO:
  - `load_mcp_tools(server_path=None)`: connect the GIVEN MCP server over stdio
    (see langchain-mcp-adapters) and return its tools.
  - `make_mcp_node(tools, llm)`: execute one calculation step by letting the LLM
    call exactly one MCP tool, then append the result and increment the index.
  - `build_graph(llm=None, retriever=None, tools=None)`: assemble
    planner -> supervisor -> {rag_agent | mcp_tools} -> ... -> synthesizer.
    Inject dependencies so the graph can be unit-tested offline with fakes.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from agent.planner import make_planner
from agent.prompts import MCP_STEP_PROMPT
from agent.rag_agent import make_rag_agent
from agent.state import AnalystState
from agent.supervisor import MCP, RAG, SYNTH, make_supervisor, route_from_supervisor
from agent.synthesizer import make_synthesizer

_MCP_ERRLOG = None
DEFAULT_MCP_TIMEOUT_SECONDS = 30.0


def _ensure_mcp_subprocess_errlog() -> None:
    """Give the MCP subprocess a real stderr file descriptor under hosted runtimes."""

    from langchain_mcp_adapters import sessions

    stdio_factory = getattr(sessions.stdio_client, "__wrapped__", sessions.stdio_client)
    defaults = list(stdio_factory.__defaults__ or ())
    if not defaults:
        return
    try:
        defaults[-1].fileno()
        return
    except (AttributeError, OSError):
        pass

    candidate = sys.__stderr__
    try:
        candidate.fileno()
    except (AttributeError, OSError):
        global _MCP_ERRLOG
        if _MCP_ERRLOG is None or _MCP_ERRLOG.closed:
            _MCP_ERRLOG = open(os.devnull, "w", encoding="utf-8")
        candidate = _MCP_ERRLOG

    defaults[-1] = candidate
    stdio_factory.__defaults__ = tuple(defaults)


def _run_awaitable(awaitable):
    """Run MCP async APIs from synchronous graph construction/invocation code."""
    if not inspect.isawaitable(awaitable):
        return awaitable
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)

    # Jupyter already owns an event loop. Run the coroutine in a small helper
    # thread instead of nesting asyncio.run() in that active loop. On Windows,
    # IPython installs a selector-loop policy; that loop cannot create the
    # stdio subprocess used by the MCP client, so select a Proactor loop
    # explicitly for the helper thread.
    def run_in_helper_loop():
        if sys.platform == "win32" and hasattr(asyncio, "ProactorEventLoop"):
            with asyncio.Runner(loop_factory=asyncio.ProactorEventLoop) as runner:
                return runner.run(awaitable)
        return asyncio.run(awaitable)

    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(run_in_helper_loop).result()


def _mcp_authorization_headers(token: str | None = None) -> dict[str, str]:
    """Return bearer authentication for a remote Databricks MCP app."""
    configured_token = token or os.environ.get("MCP_SERVER_TOKEN")
    if configured_token:
        return {"Authorization": f"Bearer {configured_token}"}

    # Agent Framework workloads use short-lived Databricks credentials rather
    # than a DATABRICKS_TOKEN environment variable. WorkspaceClient discovers
    # those credentials and returns the same Authorization header shape.
    from databricks.sdk import WorkspaceClient

    profile = os.environ.get("MCP_DATABRICKS_PROFILE")
    workspace = WorkspaceClient(profile=profile) if profile else WorkspaceClient()
    headers = workspace.config.authenticate()
    authorization = headers.get("Authorization")
    if not authorization:
        raise OSError(
            "MCP_SERVER_URL is set but no bearer credential is available. Set "
            "MCP_SERVER_TOKEN or configure a Databricks OAuth profile/workload identity."
        )
    return {"Authorization": authorization}


def _remote_mcp_connection(mcp_url: str, token: str | None = None) -> dict:
    """Build the langchain-mcp-adapters streamable-HTTP connection settings."""
    base_url = mcp_url.strip().rstrip("/")
    if not base_url:
        raise ValueError("MCP_SERVER_URL must not be blank")
    endpoint = base_url if base_url.endswith("/mcp") else f"{base_url}/mcp"
    raw_timeout = os.environ.get("MCP_REQUEST_TIMEOUT", str(DEFAULT_MCP_TIMEOUT_SECONDS))
    try:
        timeout = float(raw_timeout)
    except ValueError as exc:
        raise ValueError("MCP_REQUEST_TIMEOUT must be a number of seconds") from exc
    if timeout <= 0:
        raise ValueError("MCP_REQUEST_TIMEOUT must be greater than zero")
    return {
        "url": endpoint,
        "transport": "streamable_http",
        "headers": _mcp_authorization_headers(token),
        "timeout": timeout,
        "sse_read_timeout": timeout,
    }


def load_mcp_tools(server_path: str | None = None):
    from langchain_mcp_adapters.client import MultiServerMCPClient

    mcp_url = os.environ.get("MCP_SERVER_URL")
    if mcp_url:
        direct_token = os.environ.get("MCP_SERVER_TOKEN")
        if direct_token:
            connection = _remote_mcp_connection(mcp_url, direct_token)
            client = MultiServerMCPClient({"analyst": connection})
        else:
            from databricks.sdk import WorkspaceClient
            from databricks_langchain import (
                DatabricksMCPServer,
                DatabricksMultiServerMCPClient,
            )

            profile = os.environ.get("MCP_DATABRICKS_PROFILE")
            mcp_host = os.environ.get("MCP_DATABRICKS_HOST")
            if profile:
                workspace = WorkspaceClient(profile=profile)
            elif mcp_host:
                # Use a custom host variable so Agent Framework's injected
                # M2M credentials remain enabled in Model Serving.
                workspace = WorkspaceClient(host=mcp_host)
            else:
                workspace = WorkspaceClient()
            endpoint = mcp_url.strip().rstrip("/")
            if not endpoint:
                raise ValueError("MCP_SERVER_URL must not be blank")
            if not endpoint.endswith("/mcp"):
                endpoint = f"{endpoint}/mcp"
            client = DatabricksMultiServerMCPClient(
                [
                    DatabricksMCPServer(
                        name="analyst",
                        url=endpoint,
                        workspace_client=workspace,
                    )
                ]
            )
        location = mcp_url
    else:
        _ensure_mcp_subprocess_errlog()
        resolved_path = (
            Path(server_path).expanduser().resolve()
            if server_path
            else Path(__file__).resolve().parents[1] / "tools" / "mcp_server.py"
        )
        if not resolved_path.is_file():
            raise FileNotFoundError(f"MCP server not found: {resolved_path}")
        connection = {
                "command": sys.executable,
                "args": [str(resolved_path)],
                "transport": "stdio",
        }
        client = MultiServerMCPClient({"analyst": connection})
        location = str(resolved_path)

    tools = _run_awaitable(client.get_tools())
    if not tools:
        raise RuntimeError(f"No tools discovered from MCP server: {location}")
    return tools
    raise NotImplementedError("Task 1.5: connect the MCP server and return its tools")


def _response_text(response) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ).strip()
    return str(content or "").strip()


def _tool_result_text(result) -> str:
    content = getattr(result, "content", result)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text") or block.get("content") or block))
            else:
                text = getattr(block, "text", None)
                parts.append(str(text if text is not None else block))
        return "".join(parts).strip()
    return str(content).strip()


def make_mcp_node(tools, llm):
    tool_list = list(tools)
    tool_map = {
        getattr(tool, "name", getattr(tool, "__name__", "")): tool
        for tool in tool_list
    }
    llm_with_tools = llm.bind_tools(tool_list)

    def mcp_tools(state: AnalystState) -> dict:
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
                    SystemMessage(content=MCP_STEP_PROMPT),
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
                detail = _response_text(response)
                result = "calculation error: the model did not call an MCP tool"
                if detail:
                    result += f" ({detail})"
            else:
                # The task requires one deterministic calculation per plan step.
                tool_call = tool_calls[0]
                name = tool_call.get("name", "")
                arguments = tool_call.get("args", {})
                tool = tool_map.get(name)
                if tool is None:
                    raise ValueError(f"Unknown MCP tool requested: {name!r}")
                if hasattr(tool, "ainvoke"):
                    tool_result = _run_awaitable(tool.ainvoke(arguments))
                else:
                    tool_result = tool.invoke(arguments)
                result = f"{name}: {_tool_result_text(tool_result)}"
        except Exception as exc:
            result = f"calculation error: {exc}"

        completed = list(state.get("step_results", []))
        completed.append(result)
        return {"step_results": completed, "current_step_index": index + 1}
        raise NotImplementedError("Task 1.5: implement the MCP tool node")

    return mcp_tools


def build_graph(llm=None, retriever=None, tools=None):
    if llm is None:
        from config import get_chat_llm

        llm = get_chat_llm()
    if retriever is None:
        from rag.store import get_retriever

        retriever = get_retriever()
    if tools is None:
        tools = load_mcp_tools()

    builder = StateGraph(AnalystState)
    builder.add_node("planner", make_planner(llm))
    builder.add_node("supervisor", make_supervisor(llm))
    builder.add_node(RAG, make_rag_agent(retriever, llm))
    builder.add_node(MCP, make_mcp_node(tools, llm))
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
    raise NotImplementedError("Task 1.7: wire and compile the full graph")
