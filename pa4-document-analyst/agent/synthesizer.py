"""Synthesizer node (Task 1.6).

TODO: Implement `make_synthesizer(llm)` returning a node that combines
step_results into one cited answer and writes it to BOTH `final_answer` AND
the `messages` channel as an AIMessage (required for the OpenAI-compatible
serving contract — see spec Task 1.6).
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.prompts import SYNTHESIZER_PROMPT
from agent.state import AnalystState


def _original_question(state: AnalystState) -> str:
    messages = state.get("messages", [])
    for message in reversed(messages):
        message_type = getattr(message, "type", None)
        role = message.get("role") if isinstance(message, dict) else None
        if message_type in {"human", "user"} or role == "user":
            content = message.get("content", "") if isinstance(message, dict) else message.content
            return str(content)
    if messages:
        last = messages[-1]
        return str(last.get("content", "") if isinstance(last, dict) else getattr(last, "content", ""))
    return ""


def _answer_text(response) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ).strip()
    return str(content or "").strip()


def make_synthesizer(llm):
    def synthesizer(state: AnalystState) -> dict:
        question = _original_question(state)
        results = state.get("step_results", [])
        numbered_results = "\n".join(
            f"Step {i + 1}: {result}" for i, result in enumerate(results)
        ) or "No step results were produced."
        response = llm.invoke(
            [
                SystemMessage(content=SYNTHESIZER_PROMPT),
                HumanMessage(
                    content=(
                        f"Original question:\n{question}\n\n"
                        f"Completed step results:\n{numbered_results}"
                    )
                ),
            ]
        )
        answer = _answer_text(response)
        if not answer:
            answer = "I could not synthesize a final answer from the completed steps."
        return {"final_answer": answer, "messages": [AIMessage(content=answer)]}
        raise NotImplementedError("Task 1.6: implement the synthesizer node")

    return synthesizer
