"""Supervisor node + routing edge (Task 1.3).

TODO:
  - `make_supervisor(llm)`: if current_step_index >= len(plan) -> next_agent =
    'synthesizer'; else classify the current step to 'rag_agent' or 'mcp_tools'.
  - `route_from_supervisor(state)`: return state["next_agent"] for the
    conditional edge.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from agent.prompts import SUPERVISOR_PROMPT
from agent.state import AnalystState

RAG = "rag_agent"
MCP = "mcp_tools"
SYNTH = "synthesizer"


def _content_text(message) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content or "")


def _fallback_route(step: str) -> str:
    calculation_terms = (
        "calculate",
        "compute",
        "percentage",
        "percent",
        "growth",
        "cagr",
        "compare",
        "difference",
        "convert",
        "ratio",
        "increase",
        "decrease",
        "project",
        "multiply",
        "divide",
    )
    lowered = step.lower()
    return MCP if any(term in lowered for term in calculation_terms) else RAG


def make_supervisor(llm):
    def supervisor(state: AnalystState) -> dict:
        plan = state.get("plan", [])
        index = state.get("current_step_index", 0)
        if index >= len(plan):
            return {"next_agent": SYNTH}

        current_step = plan[index]
        prior_results = state.get("step_results", [])
        context = "\n".join(f"Step {i + 1}: {result}" for i, result in enumerate(prior_results))
        response = llm.invoke(
            [
                SystemMessage(content=SUPERVISOR_PROMPT),
                HumanMessage(
                    content=(
                        f"Current step: {current_step}\n"
                        f"Prior results (context only):\n{context or 'None'}"
                    )
                ),
            ]
        )
        decision = _content_text(response).strip().lower().replace("-", "_")
        if MCP in decision or decision in {"mcp", "math", "calculation", "tools"}:
            route = MCP
        elif RAG in decision or decision in {"rag", "retrieval", "document"}:
            route = RAG
        else:
            route = _fallback_route(current_step)
        return {"next_agent": route}
        raise NotImplementedError("Task 1.3: implement the supervisor node")

    return supervisor


def route_from_supervisor(state: AnalystState) -> str:
    route = state.get("next_agent", "")
    if route not in {RAG, MCP, SYNTH}:
        raise ValueError(f"Unknown supervisor route: {route!r}")
    return route
    raise NotImplementedError("Task 1.3: return state['next_agent']")
