from datetime import datetime, timezone
from typing import Any

from .lakebase import LakebaseConfig, init_lakebase_config, lakebase_context, run_async
from .memory_tools import safe_user_namespace_label


THREAD_OWNERS_NAMESPACE = ("thread_owners",)
USER_SESSIONS_NAMESPACE = "user_sessions"
USER_MEMORIES_NAMESPACE = "user_memories"


class SessionService:
    def __init__(self, lakebase_config: LakebaseConfig | None = None) -> None:
        self.lakebase_config = lakebase_config or init_lakebase_config()

    def register_thread(self, *, thread_id: str, user_id: str) -> None:
        async def operation() -> None:
            async with lakebase_context(self.lakebase_config) as (_checkpointer, store):
                owner = await store.aget(THREAD_OWNERS_NAMESPACE, thread_id)
                now = _now_iso()

                if owner is None:
                    await store.aput(
                        THREAD_OWNERS_NAMESPACE,
                        thread_id,
                        {
                            "thread_id": thread_id,
                            "user_id": user_id,
                            "created_at": now,
                            "updated_at": now,
                        },
                        index=False,
                    )
                    created_at = now
                else:
                    owner_value = _item_value(owner)
                    if owner_value.get("user_id") != user_id:
                        return
                    created_at = owner_value.get("created_at", now)

                session_namespace = _user_sessions_namespace(user_id)
                existing_session = await store.aget(session_namespace, thread_id)
                existing_value = _item_value(existing_session) if existing_session else {}
                session = {
                    "thread_id": thread_id,
                    "user_id": user_id,
                    "created_at": existing_value.get("created_at", created_at),
                    "updated_at": now,
                    "message_count": existing_value.get("message_count", 0),
                }
                await store.aput(session_namespace, thread_id, session, index=False)

        run_async(operation())

    def touch_thread(self, *, thread_id: str, user_id: str) -> None:
        async def operation() -> None:
            async with lakebase_context(self.lakebase_config) as (checkpointer, store):
                if not await _is_thread_owner(store, thread_id=thread_id, user_id=user_id):
                    return

                session_namespace = _user_sessions_namespace(user_id)
                existing_session = await store.aget(session_namespace, thread_id)
                existing_value = _item_value(existing_session) if existing_session else {}
                now = _now_iso()
                message_count = await _get_checkpoint_message_count(checkpointer, thread_id)
                if message_count is None:
                    message_count = existing_value.get("message_count", 0)

                session = {
                    "thread_id": thread_id,
                    "user_id": user_id,
                    "created_at": existing_value.get("created_at", now),
                    "updated_at": now,
                    "message_count": message_count,
                }
                await store.aput(session_namespace, thread_id, session, index=False)

        run_async(operation())

    def get_sessions(self, *, user_id: str) -> list[dict]:
        async def operation() -> list[dict]:
            async with lakebase_context(self.lakebase_config) as (_checkpointer, store):
                results = await store.asearch(_user_sessions_namespace(user_id), limit=100)
                sessions = []
                for item in results:
                    value = _item_value(item)
                    if value.get("user_id") != user_id:
                        continue
                    sessions.append(
                        {
                            "thread_id": value.get("thread_id", _item_key(item)),
                            "user_id": value.get("user_id", user_id),
                            "created_at": value.get("created_at", ""),
                            "updated_at": value.get("updated_at", ""),
                            "message_count": value.get("message_count", 0),
                        }
                    )

                return sorted(sessions, key=lambda row: row.get("updated_at", ""), reverse=True)

        return run_async(operation())

    def load_thread_history(self, *, thread_id: str, user_id: str) -> list[dict]:
        async def operation() -> list[dict]:
            async with lakebase_context(self.lakebase_config) as (checkpointer, store):
                if not await _is_thread_owner(store, thread_id=thread_id, user_id=user_id):
                    return []

                checkpoint = await _get_checkpoint(checkpointer, thread_id)
                messages = _extract_messages_from_checkpoint(checkpoint)
                return [_message_to_display_dict(message) for message in messages if _is_display_message(message)]

        return run_async(operation())

    def clear_thread(self, *, thread_id: str, user_id: str) -> bool:
        async def operation() -> bool:
            async with lakebase_context(self.lakebase_config) as (checkpointer, store):
                if not await _is_thread_owner(store, thread_id=thread_id, user_id=user_id):
                    return False

                await _delete_checkpoint_thread(checkpointer, thread_id)
                await store.adelete(THREAD_OWNERS_NAMESPACE, thread_id)
                await store.adelete(_user_sessions_namespace(user_id), thread_id)
                return True

        return run_async(operation())

    def list_user_memories(self, *, user_id: str) -> list[dict]:
        async def operation() -> list[dict]:
            async with lakebase_context(self.lakebase_config) as (_checkpointer, store):
                results = await store.asearch(_user_memories_namespace(user_id), limit=100)
                memories = []
                for item in results:
                    value = _item_value(item)
                    memories.append(
                        {
                            "key": _item_key(item),
                            "data": value.get("data", value) if isinstance(value, dict) else value,
                            "created_at": value.get("created_at", "") if isinstance(value, dict) else "",
                        }
                    )
                return memories

        return run_async(operation())


def _user_sessions_namespace(user_id: str) -> tuple[str, str]:
    return (USER_SESSIONS_NAMESPACE, safe_user_namespace_label(user_id))


def _user_memories_namespace(user_id: str) -> tuple[str, str]:
    return (USER_MEMORIES_NAMESPACE, safe_user_namespace_label(user_id))


async def _is_thread_owner(store: Any, *, thread_id: str, user_id: str) -> bool:
    owner = await store.aget(THREAD_OWNERS_NAMESPACE, thread_id)
    if owner is None:
        return False
    return _item_value(owner).get("user_id") == user_id


async def _get_checkpoint(checkpointer: Any, thread_id: str) -> Any:
    try:
        checkpoint_tuple = await checkpointer.aget_tuple(
            {"configurable": {"thread_id": thread_id}}
        )
    except Exception:
        return None
    return getattr(checkpoint_tuple, "checkpoint", None) if checkpoint_tuple else None


async def _get_checkpoint_message_count(checkpointer: Any, thread_id: str) -> int | None:
    checkpoint = await _get_checkpoint(checkpointer, thread_id)
    messages = _extract_messages_from_checkpoint(checkpoint)
    if messages:
        return len([message for message in messages if _is_display_message(message)])
    return None


async def _delete_checkpoint_thread(checkpointer: Any, thread_id: str) -> None:
    delete_thread = getattr(checkpointer, "adelete_thread", None)
    if delete_thread is None:
        return
    await delete_thread(thread_id)


def _extract_messages_from_checkpoint(checkpoint: Any) -> list[Any]:
    if not checkpoint:
        return []

    if isinstance(checkpoint, dict):
        channel_values = checkpoint.get("channel_values", {})
        messages = channel_values.get("messages")
        if isinstance(messages, list):
            return messages

        direct_messages = checkpoint.get("messages")
        if isinstance(direct_messages, list):
            return direct_messages

    channel_values = getattr(checkpoint, "channel_values", None)
    if isinstance(channel_values, dict) and isinstance(channel_values.get("messages"), list):
        return channel_values["messages"]

    return []


def _is_display_message(message: Any) -> bool:
    role = _message_role(message)
    content = _message_content(message)
    return role in {"user", "assistant"} and bool(content)


def _message_to_display_dict(message: Any) -> dict:
    return {"role": _message_role(message), "content": _message_content(message)}


def _message_role(message: Any) -> str:
    message_type = getattr(message, "type", None)
    if message_type == "human":
        return "user"
    if message_type == "ai":
        return "assistant"

    if isinstance(message, dict):
        role = message.get("role") or message.get("type")
        if role == "human":
            return "user"
        if role == "ai":
            return "assistant"
        if role in {"user", "assistant"}:
            return role

    return str(message_type or "")


def _message_content(message: Any) -> str:
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content", "")
    if isinstance(content, str):
        return content
    return str(content) if content is not None else ""


def _item_key(item: Any) -> str:
    return str(getattr(item, "key", None) or _dict_get(item, "key") or "")


def _item_value(item: Any) -> dict:
    value = getattr(item, "value", None) or _dict_get(item, "value") or {}
    return value if isinstance(value, dict) else {}


def _dict_get(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        return value.get(key)
    return None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
