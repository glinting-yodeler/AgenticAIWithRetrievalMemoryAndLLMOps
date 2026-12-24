import inspect
import os
from collections.abc import Iterator
from typing import Any

from databricks_langchain import ChatDatabricks
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import ConfigurableField
from langchain_core.tools import BaseTool

from . import tools as local_tools
from .prompts import SYSTEM_PROMPT


DEFAULT_ENDPOINT_NAME = "databricks-meta-llama-3-3-70b-instruct"


class Agent:
    def __init__(
        self,
        endpoint_name: str | None = None,
        system_prompt: str | None = None,
        tools: list | None = None,
        temperature: float = 0.7,
    ) -> None:
        load_dotenv()

        endpoint = endpoint_name or os.getenv("LLM_ENDPOINT_NAME") or DEFAULT_ENDPOINT_NAME
        prompt = system_prompt if system_prompt is not None else SYSTEM_PROMPT
        agent_tools = tools if tools is not None else self._discover_local_tools()

        model = ChatDatabricks(endpoint=endpoint, temperature=temperature)
        configured_model = model.configurable_fields(
            temperature=ConfigurableField(
                id="llm_temperature",
                name="LLM temperature",
                description="Runtime temperature for the Databricks chat model.",
            )
        )

        self.endpoint_name = endpoint
        self.system_prompt = prompt
        self._agent_tools = list(agent_tools)
        self._configured_model = configured_model
        self._agent = create_agent(
            model=self._configured_model,
            tools=self._agent_tools,
            system_prompt=self.system_prompt,
        )

    def invoke(self, message: str, config: dict | None = None) -> str:
        inputs = self._build_inputs(message)
        result = self._agent.invoke(inputs, config=config)
        content = result["messages"][-1].content
        return content if isinstance(content, str) else str(content)

    def stream(self, message: str, config: dict | None = None) -> Iterator[str]:
        inputs = self._build_inputs(message)

        for chunk, _metadata in self._agent.stream(inputs, config=config, stream_mode="messages"):
            if not isinstance(chunk, AIMessageChunk):
                continue

            text = self._extract_chunk_text(chunk.content)
            if text:
                yield text

    @property
    def tools(self) -> list:
        return self._agent_tools

    @staticmethod
    def _build_inputs(message: str) -> dict[str, list[dict[str, str]]]:
        return {"messages": [{"role": "user", "content": message}]}

    @staticmethod
    def _discover_local_tools() -> list[BaseTool]:
        discovered = []
        for _name, value in inspect.getmembers(local_tools):
            if isinstance(value, BaseTool):
                discovered.append(value)
        return discovered

    @staticmethod
    def _extract_chunk_text(content: Any) -> str:
        if isinstance(content, str):
            return content

        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "".join(parts)

        return ""
