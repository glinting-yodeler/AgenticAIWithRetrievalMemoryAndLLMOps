from collections.abc import Iterator
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessageChunk, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from .agent import Agent
from .lakebase import LakebaseConfig, iterate_async, lakebase_context, run_async
from .memory_tools import create_memory_tools
from .session_service import SessionService


NOT_FOUND_OR_UNAUTHORIZED = "No conversation found for your user."


class MemoryAgent(Agent):
    def __init__(
        self,
        endpoint_name: str | None = None,
        system_prompt: str | None = None,
        tools: list | None = None,
        temperature: float = 0.7,
        lakebase_config: LakebaseConfig | None = None,
    ) -> None:
        super().__init__(
            endpoint_name=endpoint_name,
            system_prompt=system_prompt,
            tools=tools,
            temperature=temperature,
        )

        self._default_temperature = temperature
        self._lakebase_config = lakebase_config
        self._session_service = SessionService(lakebase_config) if lakebase_config else None
        self._base_tools = list(self._agent_tools)

        if self._lakebase_config is not None:
            self._memory_tools = create_memory_tools()
            self._agent_tools = self._base_tools + self._memory_tools
        else:
            self._memory_tools = []
            self._memory_checkpointer = InMemorySaver()
            self._agent = create_agent(
                model=self._configured_model,
                tools=self._base_tools,
                system_prompt=self.system_prompt,
                checkpointer=self._memory_checkpointer,
            )

    @property
    def has_lakebase(self) -> bool:
        return self._lakebase_config is not None

    def invoke(
        self,
        message: str,
        *,
        thread_id: str,
        user_id: str,
        temperature: float | None = None,
    ) -> str:
        if self.has_lakebase:
            return self._invoke_lakebase(
                message,
                thread_id=thread_id,
                user_id=user_id,
                temperature=temperature,
            )

        config = self._build_memory_config(
            thread_id=thread_id,
            user_id=user_id,
            temperature=temperature,
        )
        result = self._agent.invoke(self._build_inputs(message), config=config)
        return _content_to_str(result["messages"][-1].content)

    def stream(
        self,
        message: str,
        *,
        thread_id: str,
        user_id: str,
        temperature: float | None = None,
    ) -> Iterator[str]:
        if self.has_lakebase:
            yield from self._stream_lakebase(
                message,
                thread_id=thread_id,
                user_id=user_id,
                temperature=temperature,
            )
            return

        config = self._build_memory_config(
            thread_id=thread_id,
            user_id=user_id,
            temperature=temperature,
        )
        for chunk, _metadata in self._agent.stream(
            self._build_inputs(message),
            config=config,
            stream_mode="messages",
        ):
            if isinstance(chunk, AIMessageChunk):
                text = self._extract_chunk_text(chunk.content)
                if text:
                    yield text

    def summarize(self, *, thread_id: str, user_id: str) -> str:
        if not self.has_lakebase or self._session_service is None:
            return NOT_FOUND_OR_UNAUTHORIZED

        history = self._session_service.load_thread_history(thread_id=thread_id, user_id=user_id)
        if not history:
            return NOT_FOUND_OR_UNAUTHORIZED

        transcript = "\n".join(
            f"{message['role']}: {message['content']}" for message in history
        )
        prompt = (
            "Summarize this conversation briefly and neutrally. "
            "Focus on the user's goal, key facts, and any decisions.\n\n"
            f"{transcript}"
        )
        response = self._configured_model.invoke(
            [HumanMessage(content=prompt)],
            config={"configurable": {"llm_temperature": 0.0}},
        )
        return _content_to_str(response.content)

    def _invoke_lakebase(
        self,
        message: str,
        *,
        thread_id: str,
        user_id: str,
        temperature: float | None,
    ) -> str:
        assert self._lakebase_config is not None
        assert self._session_service is not None

        self._session_service.register_thread(thread_id=thread_id, user_id=user_id)

        async def operation() -> str:
            async with lakebase_context(self._lakebase_config) as (checkpointer, store):
                graph = create_agent(
                    model=self._configured_model,
                    tools=self._agent_tools,
                    system_prompt=self.system_prompt,
                    checkpointer=checkpointer,
                    store=store,
                )
                result = await graph.ainvoke(
                    self._build_inputs(message),
                    config=self._build_memory_config(
                        thread_id=thread_id,
                        user_id=user_id,
                        temperature=temperature,
                        store=store,
                    ),
                )
                return _content_to_str(result["messages"][-1].content)

        response = run_async(operation())
        self._session_service.touch_thread(thread_id=thread_id, user_id=user_id)
        return response

    def _stream_lakebase(
        self,
        message: str,
        *,
        thread_id: str,
        user_id: str,
        temperature: float | None,
    ) -> Iterator[str]:
        assert self._lakebase_config is not None
        assert self._session_service is not None

        self._session_service.register_thread(thread_id=thread_id, user_id=user_id)

        async def operation():
            async with lakebase_context(self._lakebase_config) as (checkpointer, store):
                graph = create_agent(
                    model=self._configured_model,
                    tools=self._agent_tools,
                    system_prompt=self.system_prompt,
                    checkpointer=checkpointer,
                    store=store,
                )
                async for chunk, _metadata in graph.astream(
                    self._build_inputs(message),
                    config=self._build_memory_config(
                        thread_id=thread_id,
                        user_id=user_id,
                        temperature=temperature,
                        store=store,
                    ),
                    stream_mode="messages",
                ):
                    if isinstance(chunk, AIMessageChunk):
                        text = self._extract_chunk_text(chunk.content)
                        if text:
                            yield text

        completed = False
        try:
            for token in iterate_async(operation()):
                yield token
            completed = True
        finally:
            if completed:
                self._session_service.touch_thread(thread_id=thread_id, user_id=user_id)

    def _build_memory_config(
        self,
        *,
        thread_id: str,
        user_id: str,
        temperature: float | None,
        store: Any | None = None,
    ) -> dict:
        configurable: dict[str, Any] = {
            "thread_id": thread_id,
            "user_id": user_id,
            "llm_temperature": self._temperature_value(temperature),
        }
        if store is not None:
            configurable["store"] = store
        return {"configurable": configurable}

    def _temperature_value(self, temperature: float | None) -> float:
        return self._default_temperature if temperature is None else temperature


def _content_to_str(content: Any) -> str:
    if isinstance(content, str):
        return content
    return str(content)
