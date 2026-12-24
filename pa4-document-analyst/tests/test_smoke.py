"""Offline smoke test for the Document Analyst graph (Bonus A test target).

This is the target the Bonus A CI pipeline runs to prove the graph wires up
before any deploy. Fill it in once your nodes are implemented.

TODO (Task 1.7 / Bonus A):
  - Build fake LLM / retriever / tool objects (no Databricks, no network).
  - Call `build_graph(llm=FakeLLM(), retriever=FakeRetriever(), tools=[FakeTool()])`.
  - Invoke it on a combined retrieval+calculation query and assert that a plan was
    produced, both specialists ran, and the final answer surfaced on messages[-1].

Run:  uv run pytest -q
"""

from __future__ import annotations

import os
import sys

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_graph_module_imports():
    """Minimal collection guard: the graph module must import cleanly."""
    from agent.graph import build_graph  # noqa: F401


class FakeLLM:
    """Scripted LLM covering every node without credentials or network access."""

    def __init__(self):
        self.bound_tools = []

    def bind_tools(self, tools):
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages):
        system = messages[0].content.lower()
        human = messages[-1].content

        if "planning component" in system:
            return AIMessage(
                content=(
                    '["Find Meridian FY2023 net revenue in the annual report", '
                    '"Using the revenue from step 1, calculate one year of 10% growth"]'
                )
            )

        if "supervisor routing" in system:
            if "calculate" in human.lower():
                return AIMessage(content="mcp_tools")
            return AIMessage(content="rag_agent")

        if "extract one factual result" in system:
            return AIMessage(
                content="Meridian FY2023 net revenue was ¥16.91 trillion "
                "[source: annual_report.pdf, p.4]"
            )

        if "calculation specialist" in system:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "growth_rate",
                        "args": {"start_value": 16.91, "rate": 0.10, "years": 1},
                        "id": "fake-growth-call",
                        "type": "tool_call",
                    }
                ],
            )

        if "final synthesizer" in system:
            return AIMessage(
                content=(
                    "Meridian's FY2023 net revenue was ¥16.91 trillion "
                    "[source: annual_report.pdf, p.4]. After 10% growth it would be "
                    "approximately ¥18.60 trillion."
                )
            )

        raise AssertionError(f"Unexpected fake LLM prompt: {system}")


class FakeRetriever:
    def __init__(self):
        self.queries = []

    def invoke(self, query):
        self.queries.append(query)
        return [
            Document(
                page_content="FY2023 net revenue was ¥16,910 billion (¥16.91 trillion).",
                metadata={"source": "annual_report.pdf", "page": 4},
            )
        ]


class FakeTool:
    name = "growth_rate"
    description = "Project a value under compound annual growth."

    def __init__(self):
        self.calls = []

    async def ainvoke(self, arguments):
        self.calls.append(arguments)
        value = arguments["start_value"] * (1 + arguments["rate"]) ** arguments["years"]
        return f"{value:.3f}"


def test_combined_query_runs_both_specialists_and_synthesizes():
    """Compile and execute the full graph with no Databricks or MCP subprocess calls."""
    from agent.graph import build_graph

    retriever = FakeRetriever()
    tool = FakeTool()
    graph = build_graph(llm=FakeLLM(), retriever=retriever, tools=[tool])

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "What was Meridian's FY2023 revenue, and what would it be "
                        "after a 10% increase?"
                    )
                )
            ]
        }
    )

    assert len(result["plan"]) == 2
    assert result["current_step_index"] == len(result["plan"])
    assert len(result["step_results"]) == 2
    assert retriever.queries == [result["plan"][0]]
    assert tool.calls == [{"start_value": 16.91, "rate": 0.10, "years": 1}]
    assert "annual_report.pdf" in result["step_results"][0]
    assert "growth_rate" in result["step_results"][1]
    assert result["final_answer"]
    assert result["messages"][-1].content == result["final_answer"]
