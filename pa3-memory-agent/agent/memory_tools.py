import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool


USER_MEMORY_NAMESPACE = "user_memories"


def create_memory_tools() -> list:
    @tool
    async def get_user_memory(query: str, config: RunnableConfig) -> str:
        """Search the current user's saved durable memories."""
        context = _get_memory_context(config)
        if isinstance(context, str):
            return context

        user_id, store = context
        namespace = _user_memory_namespace(user_id)
        results = await store.asearch(namespace, query=query, limit=5)
        if not results:
            return "No saved memory found for your user."

        lines = []
        for item in results:
            key = _item_key(item)
            value = _item_value(item)
            data = value.get("data", value) if isinstance(value, dict) else value
            lines.append(f"- {key}: {json.dumps(data, sort_keys=True)}")

        return "Saved memories:\n" + "\n".join(lines)

    @tool
    async def save_user_memory(key: str, json_data: str, config: RunnableConfig) -> str:
        """Save one durable JSON object for the current user."""
        context = _get_memory_context(config)
        if isinstance(context, str):
            return context

        user_id, store = context
        try:
            parsed_data = json.loads(json_data)
        except json.JSONDecodeError as exc:
            return f"Invalid JSON for memory `{key}`: {exc.msg}."

        if not isinstance(parsed_data, dict):
            return "Memory JSON must be an object, such as {\"preference\": \"value\"}."

        value = {
            "memory_text": f"{key}: {json.dumps(parsed_data)}",
            "data": parsed_data,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "user_id": user_id,
        }

        await store.aput(_user_memory_namespace(user_id), key, value)
        return f"Saved memory `{key}` for the current user."

    @tool
    async def delete_user_memory(key: str, config: RunnableConfig) -> str:
        """Delete one saved durable memory for the current user."""
        context = _get_memory_context(config)
        if isinstance(context, str):
            return context

        user_id, store = context
        namespace = _user_memory_namespace(user_id)
        existing = await store.aget(namespace, key)
        if existing is None:
            return f"No saved memory found for key `{key}`."

        await store.adelete(namespace, key)
        return f"Deleted memory `{key}` for the current user."

    return [get_user_memory, save_user_memory, delete_user_memory]


def _get_memory_context(config: RunnableConfig) -> tuple[str, Any] | str:
    configurable = config.get("configurable", {}) if config else {}
    user_id = configurable.get("user_id")
    store = configurable.get("store")

    if not user_id:
        return "Persistent memory is unavailable because no user_id was provided."
    if store is None:
        return "Persistent memory is unavailable because no Lakebase store was provided."

    return user_id, store


def safe_user_namespace_label(user_id: str) -> str:
    digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()
    return f"user_{digest}"


def _user_memory_namespace(user_id: str) -> tuple[str, str]:
    return (USER_MEMORY_NAMESPACE, safe_user_namespace_label(user_id))


def _item_key(item: Any) -> str:
    return str(getattr(item, "key", None) or _dict_get(item, "key") or "<unknown>")


def _item_value(item: Any) -> Any:
    return getattr(item, "value", None) or _dict_get(item, "value") or {}


def _dict_get(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        return value.get(key)
    return None
