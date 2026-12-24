"""Planner node (Task 1.2).

TODO: Implement `make_planner(llm)` returning a node that:
  - reads the user question from state["messages"],
  - asks the LLM (PLANNER_PROMPT) for a JSON list of 2-5 steps,
  - parses it robustly (fallback to a single step on parse failure),
  - returns {"plan": [...], "current_step_index": 0, "step_results": []}.
"""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from agent.prompts import PLANNER_PROMPT
from agent.state import AnalystState


def _message_text(message) -> str:
    """Return plain text from a LangChain message or OpenAI-style dictionary."""
    content = message.get("content", "") if isinstance(message, dict) else getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return str(content or "")


def _parse_plan(raw: str, fallback: str) -> list[str]:
    """Parse and validate the planner's JSON, falling back without crashing."""
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1)

    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return [fallback]

    if not isinstance(parsed, list):
        return [fallback]
    plan = [step.strip() for step in parsed if isinstance(step, str) and step.strip()]
    if not 2 <= len(plan) <= 5:
        return [fallback]
    return plan


def make_planner(llm):
    def planner(state: AnalystState) -> dict:
        messages = state.get("messages", [])
        question = _message_text(messages[-1]) if messages else ""
        if not question.strip():
            question = "Answer the user's document-analysis request"

        response = llm.invoke(
            [
                SystemMessage(content=PLANNER_PROMPT),
                HumanMessage(content=question),
            ]
        )
        plan = _parse_plan(_message_text(response), question)
        return {"plan": plan, "current_step_index": 0, "step_results": []}
        raise NotImplementedError("Task 1.2: implement the planner node")

    return planner
