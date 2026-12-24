"""Part 2 graph with routed RAG, Genie, and Unity Catalog specialists.

The original MCP graph and the Part 1 UC-only graph are imported and reused but
never modified. All clients and graph dependencies are created lazily.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_EXTRA_AGENT_DIR = Path(__file__).resolve().parent
try:
    sys.path.remove(str(_REPOSITORY_ROOT))
except ValueError:
    pass
sys.path.insert(0, str(_REPOSITORY_ROOT))
if str(_EXTRA_AGENT_DIR) not in sys.path:
    sys.path.insert(1, str(_EXTRA_AGENT_DIR))

from graph_uc import (
    _default_dependencies,
    _message_text,
    load_uc_tools,
    make_uc_tools_node,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from agent.planner import _message_text as _planner_message_text
from agent.rag_agent import make_rag_agent
from agent.state import AnalystState
from agent.supervisor import MCP, RAG, SYNTH

GENIE = "genie"

MULTI_PLANNER_PROMPT = """You plan work for a financial document analyst.
Break the request into 1-5 simple, sequential, atomic steps.

Available specialists:
- Genie queries governed tables for rankings, aggregations, comparisons,
  fiscal-year analysis, segment analysis, and income-statement line items.
- RAG retrieves narrative facts, risks, strategy, explanations, and management
  commentary from the annual report.
- Unity Catalog functions perform deterministic calculations, percentage
  change, value comparison, unit conversion, and compound growth.

Put retrieval before any calculation that needs the retrieved value. Use one
step when one specialist can fully satisfy the request. Do not invent a
verification, comparison, calculation, or presentation step the user did not
request. Return only a valid JSON list of 1-5 strings.
"""

MULTI_SUPERVISOR_PROMPT = """Route one plan step to exactly one specialist.
Return exactly one label and nothing else:
- genie: structured table work such as ranking, aggregation, sorting, highest
  or lowest, year-over-year analysis, segment comparison, margin comparison,
  or income-statement line-item lookup
- rag_agent: prose retrieval such as risks, strategy, causes, outlook,
  qualitative explanation, policy, or management commentary
- mcp_tools: a deterministic numeric transformation using a governed Unity
  Catalog function

Use the step's meaning and prior-result dependency. A numeric transformation of
a value retrieved in an earlier step belongs to mcp_tools.
"""

MULTI_SYNTHESIZER_PROMPT = """You are the final Meridian analyst synthesizer.
Answer only from the completed step results. For Genie results, verbalize the
structured rows clearly, preserve ranking/order, state exact monetary values as
raw Japanese yen unless a conversion was performed, name relevant segments,
and preserve the [source: catalog.schema.table] provenance phrase. Disclose
synthetic data when a result says it is synthetic. For RAG results, preserve
real [source: filename, p.N] citations. Explain UC Function calculations.
Never expose raw SDK objects or invent values, SQL results, or citations.
"""
PROMPT_URI_ENV = "EC_MULTI_SYNTHESIZER_PROMPT_URI"
_PROMPT_LOAD_LOCK = threading.Lock()

_GENIE_SIGNALS = (
    "rank",
    "ranking",
    "aggregate",
    "aggregation",
    "sort",
    "highest",
    "lowest",
    "largest",
    "smallest",
    "year-over-year",
    "year over year",
    "yoy",
    "segment",
    "operating margin",
    "income statement",
    "line item",
    "group by",
    "table",
)
_TOOL_SIGNALS = (
    "calculate",
    "compute",
    "percentage change",
    "compound growth",
    "project",
    "convert",
    "compare values",
    "multiply",
    "divide",
)
_RAG_SIGNALS = (
    "risk",
    "strategy",
    "why",
    "cause",
    "reason",
    "outlook",
    "management",
    "commentary",
    "policy",
    "describe",
    "explain",
)
_STRUCTURED_OPERATIONS = (
    "rank",
    "ranking",
    "compare",
    "highest",
    "lowest",
    "aggregate",
    "group by",
    "year-over-year",
    "year over year",
    "yoy",
)


def is_direct_report_fact(step: str) -> bool:
    """Identify headline net-revenue lookups that should retain report evidence."""

    lowered = step.lower()
    return (
        "net revenue" in lowered
        and not any(signal in lowered for signal in _STRUCTURED_OPERATIONS)
        and not any(signal in lowered for signal in _TOOL_SIGNALS)
    )


def _original_question(state: AnalystState) -> str:
    messages = state.get("messages", [])
    for message in reversed(messages):
        role = message.get("role") if isinstance(message, dict) else None
        message_type = getattr(message, "type", None)
        if role == "user" or message_type in {"human", "user"}:
            return _planner_message_text(message)
    return _planner_message_text(messages[-1]) if messages else ""


def _parse_multi_plan(raw: str, fallback: str) -> list[str]:
    text = raw.strip()
    fenced = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced:
        text = fenced.group(1)
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return [fallback]
    if not isinstance(parsed, list):
        return [fallback]
    plan = [step.strip() for step in parsed if isinstance(step, str) and step.strip()]
    return plan if 1 <= len(plan) <= 5 else [fallback]


def make_multi_planner(llm: Any):
    """Create a planner aware of all three specialist classes."""

    def planner(state: AnalystState) -> dict:
        question = _original_question(state).strip()
        if not question:
            question = "Answer the user's Meridian analysis question"
        response = llm.invoke(
            [
                SystemMessage(content=MULTI_PLANNER_PROMPT),
                HumanMessage(content=question),
            ]
        )
        plan = _parse_multi_plan(_planner_message_text(response), question)
        return {"plan": plan, "current_step_index": 0, "step_results": []}

    return planner


def fallback_route(step: str) -> str:
    """Apply deterministic semantic fallbacks when the LLM label is invalid."""

    lowered = step.lower()
    if any(signal in lowered for signal in _TOOL_SIGNALS):
        return MCP
    if any(signal in lowered for signal in _RAG_SIGNALS):
        return RAG
    if any(signal in lowered for signal in _GENIE_SIGNALS):
        return GENIE
    return RAG


def make_multi_supervisor(llm: Any):
    """Create the semantic three-way specialist supervisor."""

    def supervisor(state: AnalystState) -> dict:
        plan = state.get("plan", [])
        index = state.get("current_step_index", 0)
        if index >= len(plan):
            return {"next_agent": SYNTH}
        step = plan[index]
        if is_direct_report_fact(step):
            return {"next_agent": RAG}
        prior = "\n".join(
            f"Step {position + 1}: {value}"
            for position, value in enumerate(state.get("step_results", []))
        )
        response = llm.invoke(
            [
                SystemMessage(content=MULTI_SUPERVISOR_PROMPT),
                HumanMessage(content=f"Current step: {step}\nPrior results:\n{prior or 'None'}"),
            ]
        )
        decision = _message_text(response).lower().replace("-", "_")
        if decision == GENIE or GENIE in decision:
            route = GENIE
        elif decision == MCP or MCP in decision or decision in {"tools", "calculation"}:
            route = MCP
        elif decision == RAG or RAG in decision or decision in {"rag", "retrieval"}:
            route = RAG
        else:
            route = fallback_route(step)
        return {"next_agent": route}

    return supervisor


def route_from_multi_supervisor(state: AnalystState) -> str:
    """Return only a valid multi-agent route label."""

    route = state.get("next_agent", "")
    if route not in {GENIE, RAG, MCP, SYNTH}:
        raise ValueError(f"Unknown multi-agent supervisor route: {route!r}")
    return route


def _named_messages(result: Any) -> dict[str, str]:
    if not isinstance(result, dict):
        return {}
    parsed: dict[str, str] = {}
    for message in result.get("messages", []):
        name = str(getattr(message, "name", "") or "")
        if name:
            parsed[name] = _message_text(message)
    return parsed


def structured_result_text(generated_sql: str, rows_text: str) -> str:
    """Format Genie SQL and rows for downstream synthesis with provenance."""

    lowered = generated_sql.lower()
    if "meridian_income_statement" in lowered:
        source = "cs4603.default.meridian_income_statement"
    else:
        source = "cs4603.default.meridian_segment_financials"
    return (
        f"Genie generated SQL:\n{generated_sql or '(no SQL returned)'}\n"
        f"Genie structured rows:\n{rows_text or '(empty result)'}\n"
        f"[source: {source}]"
    )


def make_genie_node(genie_agent: Any):
    """Wrap the supported GenieAgent runnable as one LangGraph specialist."""

    def genie_node(state: AnalystState) -> dict:
        plan = state.get("plan", [])
        index = state.get("current_step_index", 0)
        if index >= len(plan):
            return {}
        step = plan[index]
        prior = "\n".join(
            f"Step {position + 1}: {value}"
            for position, value in enumerate(state.get("step_results", []))
        )
        try:
            result = genie_agent.invoke(
                {
                    "messages": [
                        HumanMessage(content=(f"{step}\nPrior step results:\n{prior or 'None'}"))
                    ]
                }
            )
            named = _named_messages(result)
            structured = structured_result_text(
                named.get("query_sql", ""),
                named.get("query_result", ""),
            )
        except Exception as exc:
            structured = f"Genie query error: {exc}"
        completed = list(state.get("step_results", []))
        completed.append(structured)
        return {"step_results": completed, "current_step_index": index + 1}

    return genie_node


def make_multi_synthesizer(llm: Any):
    """Create a synthesizer that verbalizes governed structured rows."""

    def synthesizer(state: AnalystState) -> dict:
        system_prompt = load_multi_synthesizer_prompt()
        results = state.get("step_results", [])
        numbered = (
            "\n".join(f"Step {index + 1}: {value}" for index, value in enumerate(results))
            or "No step results were produced."
        )
        response = llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(
                    content=(
                        f"Original question:\n{_original_question(state)}\n\n"
                        f"Completed step results:\n{numbered}"
                    )
                ),
            ]
        )
        answer = _message_text(response) or (
            "I could not synthesize an answer from the completed steps."
        )
        return {"final_answer": answer, "messages": [AIMessage(content=answer)]}

    return synthesizer


def load_multi_synthesizer_prompt() -> str:
    """Load a governed prompt lazily when configured, otherwise use source fallback.

    A configured registry failure is intentionally not hidden. Alias loads use a
    zero-second cache TTL so a long-lived local process observes promotion or
    rollback on its next synthesis call.
    """

    prompt_uri = os.getenv(PROMPT_URI_ENV, "").strip()
    if not prompt_uri:
        return MULTI_SYNTHESIZER_PROMPT

    import mlflow

    with _PROMPT_LOAD_LOCK:
        mlflow.set_registry_uri("databricks-uc")
        prompt = mlflow.genai.load_prompt(
            prompt_uri,
            cache_ttl_seconds=0,
        )
    template = getattr(prompt, "template", None)
    if not isinstance(template, str) or not template.strip():
        raise RuntimeError(f"Prompt Registry returned no text template: {prompt_uri}")
    return template


def _default_genie_agent(space_id: str, workspace_client: Any):
    from databricks_langchain.genie import GenieAgent

    return GenieAgent(
        genie_space_id=space_id,
        genie_agent_name="meridian_financials",
        description=(
            "Answers structured questions about Meridian segment and "
            "income-statement financials using governed Delta tables."
        ),
        include_context=True,
        client=workspace_client,
    )


def build_multi_graph(
    llm: Any | None = None,
    retriever: Any | None = None,
    tools: Any | None = None,
    workspace_client: Any | None = None,
    genie_agent: Any | None = None,
    space_id: str | None = None,
):
    """Compile planner -> supervisor -> RAG/Genie/UC tools -> synthesizer."""

    if llm is None or retriever is None:
        default_llm, default_retriever, default_workspace = _default_dependencies()
        llm = llm or default_llm
        retriever = retriever or default_retriever
        workspace_client = workspace_client or default_workspace
    if tools is None:
        tools = load_uc_tools(workspace_client=workspace_client)
    if genie_agent is None:
        resolved_space_id = (space_id or os.getenv("EC_GENIE_SPACE_ID", "")).strip()
        if not resolved_space_id:
            raise OSError("Missing required configuration: EC_GENIE_SPACE_ID")
        if workspace_client is None:
            from databricks.sdk import WorkspaceClient

            profile = os.getenv("DATABRICKS_CONFIG_PROFILE")
            workspace_client = WorkspaceClient(profile=profile) if profile else WorkspaceClient()
        genie_agent = _default_genie_agent(resolved_space_id, workspace_client)

    builder = StateGraph(AnalystState)
    builder.add_node("planner", make_multi_planner(llm))
    builder.add_node("supervisor", make_multi_supervisor(llm))
    builder.add_node(RAG, make_rag_agent(retriever, llm))
    builder.add_node(GENIE, make_genie_node(genie_agent))
    builder.add_node(MCP, make_uc_tools_node(tools, llm))
    builder.add_node(SYNTH, make_multi_synthesizer(llm))

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_from_multi_supervisor,
        {RAG: RAG, GENIE: GENIE, MCP: MCP, SYNTH: SYNTH},
    )
    builder.add_edge(RAG, "supervisor")
    builder.add_edge(GENIE, "supervisor")
    builder.add_edge(MCP, "supervisor")
    builder.add_edge(SYNTH, END)
    return builder.compile()


def routing_examples() -> str:
    """Return deterministic fallback-routing evidence for the four key cases."""

    examples = {
        "genie": fallback_route("Rank Meridian's FY2023 segments by revenue"),
        "rag": fallback_route("What risks did Meridian cite for its Automobile segment?"),
        "uc_tools": fallback_route("Calculate the percentage change from 100 to 125"),
        "combined_step_1": fallback_route("Find Meridian's highest-revenue FY2023 segment"),
        "combined_step_2": fallback_route(
            "Project that revenue after 3 years of 8% compound growth"
        ),
    }
    return json.dumps(examples, indent=2)


def trace_question(compiled_graph: Any, question: str) -> list[dict[str, Any]]:
    """Run one question and return real node-update events."""

    initial = {
        "messages": [HumanMessage(content=question)],
        "plan": [],
        "current_step_index": 0,
        "step_results": [],
        "next_agent": "",
        "final_answer": "",
    }
    return list(compiled_graph.stream(initial, stream_mode="updates"))


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "content"):
        return {
            "type": type(value).__name__,
            "name": getattr(value, "name", None),
            "content": _message_text(value),
        }
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routing-examples", action="store_true")
    parser.add_argument("--trace", help="run and print one real graph trace")
    args = parser.parse_args()
    if args.routing_examples:
        print(routing_examples())
    if args.trace:
        graph = build_multi_graph()
        print(
            json.dumps(
                _json_safe(trace_question(graph, args.trace)),
                indent=2,
                ensure_ascii=False,
            )
        )
    if not (args.routing_examples or args.trace):
        parser.error("choose --routing-examples or --trace")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Multi-agent graph operation failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
