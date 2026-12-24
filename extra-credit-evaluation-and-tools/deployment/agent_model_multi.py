"""Lazy MLflow ChatAgent wrapper for the RAG/Genie/UC multi-agent graph."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from uuid import uuid4

import mlflow
from mlflow.pyfunc import ChatAgent
from mlflow.types.agent import ChatAgentMessage, ChatAgentResponse, ChatContext

REQUIRED_ENV_VARS = (
    "EC_LLM_ENDPOINT",
    "EC_VECTOR_SEARCH_ENDPOINT",
    "EC_VECTOR_SEARCH_INDEX",
    "EC_GENIE_SPACE_ID",
)

missing = [name for name in REQUIRED_ENV_VARS if not os.environ.get(name)]
if missing:
    raise OSError("Missing required model environment variables: " + ", ".join(missing))


def _find_graph_module() -> Path:
    candidates = [
        Path(__file__).resolve().parents[1] / "agent" / "graph_multi.py",
        Path.cwd() / "ExtraCreditAssignment-1" / "agent" / "graph_multi.py",
        Path.cwd() / "graph_multi.py",
    ]
    for entry in sys.path:
        base = Path(entry or ".")
        candidates.extend(
            [
                base / "graph_multi.py",
                base / "ExtraCreditAssignment-1" / "agent" / "graph_multi.py",
            ]
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError("Could not locate the packaged multi-agent graph module")


def _load_graph_module():
    path = _find_graph_module()
    spec = importlib.util.spec_from_file_location("pa4_graph_multi_model", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load multi-agent graph module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DocumentAnalystMultiChatAgent(ChatAgent):
    """Expose the multi-agent graph using MLflow's chat contract."""

    def __init__(self) -> None:
        self._graph = None

    def _get_graph(self):
        if self._graph is None:
            self._graph = _load_graph_module().build_multi_graph()
        return self._graph

    def predict(
        self,
        messages: list[ChatAgentMessage],
        context: ChatContext | None = None,
        custom_inputs: dict | None = None,
    ) -> ChatAgentResponse:
        graph_messages = [
            {"role": message.role, "content": message.content or ""} for message in messages
        ]
        result = self._get_graph().invoke(
            {"messages": graph_messages},
            config={"recursion_limit": 40},
        )
        answer = result.get("final_answer")
        if not answer:
            returned = result.get("messages", [])
            if returned:
                answer = getattr(returned[-1], "content", "")
        if not answer:
            answer = "The Meridian multi-agent analyst returned no answer."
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


mlflow.models.set_model(DocumentAnalystMultiChatAgent())
