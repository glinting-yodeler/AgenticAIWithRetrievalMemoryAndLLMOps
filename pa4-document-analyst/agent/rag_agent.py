"""RAG agent node (Task 1.4) — retrieves from Databricks Vector Search.

TODO: Implement `make_rag_agent(retriever, llm)` returning a node that:
  - retrieves top-k chunks for the current step,
  - formats them with [source: file, p.N] citations,
  - extracts a single cited fact via the LLM (or 'not found in documents'),
  - appends the fact to step_results and increments current_step_index.
Reuse `rag/store.py::get_retriever()` so local and deployed retrieval match.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from agent.prompts import RAG_EXTRACT_PROMPT
from agent.state import AnalystState


def format_docs(docs) -> str:
    formatted = []
    for document in docs:
        metadata = getattr(document, "metadata", {}) or {}
        source = metadata.get("source") or metadata.get("source_uri") or "unknown"
        source = str(source).replace("\\", "/").rsplit("/", 1)[-1]
        raw_page = metadata.get("page")
        if isinstance(raw_page, float) and raw_page.is_integer():
            raw_page = int(raw_page)
        page = raw_page if raw_page not in (None, "") else "unknown"
        content = getattr(document, "page_content", "")
        formatted.append(f"[source: {source}, p.{page}]\n{content}")
    return "\n\n".join(formatted)
    raise NotImplementedError("Task 1.4: format retrieved docs with citations")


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


def make_rag_agent(retriever, llm):
    def rag_agent(state: AnalystState) -> dict:
        index = state.get("current_step_index", 0)
        plan = state.get("plan", [])
        if index >= len(plan):
            return {}
        current_step = plan[index]

        try:
            if hasattr(retriever, "invoke"):
                docs = retriever.invoke(current_step)
            else:
                docs = retriever.get_relevant_documents(current_step)
        except Exception as exc:
            result = f"not found in documents (retrieval error: {exc})"
        else:
            if not docs:
                result = "not found in documents"
            else:
                context = format_docs(docs)
                prior = "\n".join(
                    f"Step {i + 1}: {value}"
                    for i, value in enumerate(state.get("step_results", []))
                )
                response = llm.invoke(
                    [
                        SystemMessage(content=RAG_EXTRACT_PROMPT),
                        HumanMessage(
                            content=(
                                f"Current step: {current_step}\n"
                                f"Prior step results:\n{prior or 'None'}\n\n"
                                f"Retrieved context:\n{context}"
                            )
                        ),
                    ]
                )
                result = _response_text(response) or "not found in documents"

        completed = list(state.get("step_results", []))
        completed.append(result)
        return {"step_results": completed, "current_step_index": index + 1}
        raise NotImplementedError("Task 1.4: implement the RAG node")

    return rag_agent
