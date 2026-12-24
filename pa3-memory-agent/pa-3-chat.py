import json
import os
import re
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv

from agent import MemoryAgent
from agent.lakebase import init_lakebase_config, lakebase_context, run_async


COMMAND_PATTERN = re.compile(r"^/([\w-]+)\s*(.*)")
LAKEBASE_UNAVAILABLE = "Lakebase memory is unavailable. The app is running in in-memory fallback mode."


@st.cache_resource
def get_agent() -> tuple[MemoryAgent, str | None]:
    try:
        config = init_lakebase_config()
        _verify_lakebase(config)
        return MemoryAgent(lakebase_config=config), None
    except Exception as exc:
        return MemoryAgent(), str(exc)


def _verify_lakebase(config) -> None:
    async def operation() -> None:
        async with lakebase_context(config) as (checkpointer, store):
            assert checkpointer is not None
            assert store is not None

    run_async(operation())


def initialize_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid4())
    if "user_id" not in st.session_state:
        st.session_state.user_id = "student@example.com"
    if "temperature" not in st.session_state:
        st.session_state.temperature = 0.7
    if "agent" not in st.session_state:
        agent, lakebase_error = get_agent()
        st.session_state.agent = agent
        st.session_state.lakebase_error = lakebase_error


def render_messages() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def append_message(role: str, content: str) -> None:
    st.session_state.messages.append({"role": role, "content": content})


def format_config() -> str:
    agent = st.session_state.agent
    endpoint = getattr(agent, "endpoint_name", None) or os.getenv("LLM_ENDPOINT_NAME", "unknown")
    memory_mode = "Lakebase enabled" if agent.has_lakebase else "In-memory fallback"
    lines = [
        f"Endpoint: `{endpoint}`",
        f"Temperature: `{st.session_state.temperature}`",
        f"User ID: `{st.session_state.user_id}`",
        f"Thread ID: `{st.session_state.thread_id}`",
        f"Memory mode: `{memory_mode}`",
    ]
    if not agent.has_lakebase and st.session_state.get("lakebase_error"):
        lines.append(f"Lakebase error: `{st.session_state.lakebase_error}`")
    return "\n".join(lines)


def get_session_service():
    return getattr(st.session_state.agent, "_session_service", None)


def lakebase_required_message() -> str | None:
    agent = st.session_state.agent
    if agent.has_lakebase:
        return None
    detail = st.session_state.get("lakebase_error")
    if detail:
        return f"{LAKEBASE_UNAVAILABLE}\n\nOriginal Lakebase error: `{detail}`"
    return LAKEBASE_UNAVAILABLE


def format_sessions(sessions: list[dict]) -> str:
    if not sessions:
        return "No saved sessions found for your user."
    lines = ["Saved sessions:"]
    for session in sessions:
        lines.append(
            "- "
            f"`{session.get('thread_id', '')}` "
            f"updated `{session.get('updated_at', '')}` "
            f"messages `{session.get('message_count', 0)}`"
        )
    return "\n".join(lines)


def format_memories(memories: list[dict]) -> str:
    if not memories:
        return "No saved memory records found for your user."
    lines = ["Saved memories:"]
    for memory in memories:
        data = json.dumps(memory.get("data", {}), sort_keys=True)
        lines.append(f"- `{memory.get('key', '')}`: `{data}`")
    return "\n".join(
        lines
    )


def handle_slash_command(prompt: str) -> str | None:
    match = COMMAND_PATTERN.match(prompt)
    if not match:
        return None

    command = match.group(1).lower()
    argument = match.group(2).strip()

    if command == "help":
        return "\n".join(
            [
                "Available commands:",
                "- `/help`",
                "- `/user <id>`",
                "- `/temp <n>`",
                "- `/thread`",
                "- `/config`",
                "- `/new`",
                "- `/sessions`",
                "- `/switch <id>`",
                "- `/memory`",
                "- `/summarize`",
            ]
        )

    if command == "user":
        if not argument:
            return "Please provide a user ID, for example `/user student@example.com`."
        st.session_state.user_id = argument
        st.session_state.thread_id = str(uuid4())
        st.session_state.messages = []
        st.rerun()

    if command == "temp":
        if not argument:
            return "Please provide a temperature value between 0.0 and 1.0."
        try:
            value = float(argument)
        except ValueError:
            return f"Invalid temperature `{argument}`. Please provide a number between 0.0 and 1.0."

        clamped = min(1.0, max(0.0, value))
        st.session_state.temperature = clamped
        return f"Temperature set to `{clamped}`."

    if command == "thread":
        thread_id = st.session_state.thread_id
        return "\n".join(
            [
                f"Thread prefix: `{thread_id[:8]}`",
                f"User ID: `{st.session_state.user_id}`",
                f"Displayed messages: `{len(st.session_state.messages)}`",
            ]
        )

    if command == "config":
        return format_config()

    if command == "new":
        st.session_state.thread_id = str(uuid4())
        st.session_state.messages = []
        st.rerun()

    if command == "sessions":
        unavailable = lakebase_required_message()
        if unavailable:
            return unavailable
        service = get_session_service()
        sessions = service.get_sessions(user_id=st.session_state.user_id)
        return format_sessions(sessions)

    if command == "switch":
        unavailable = lakebase_required_message()
        if unavailable:
            return unavailable
        if not argument:
            return "Please provide a thread ID, for example `/switch <id>`."

        service = get_session_service()
        sessions = service.get_sessions(user_id=st.session_state.user_id)
        if not any(session.get("thread_id") == argument for session in sessions):
            return f"No session found matching {argument} for your user."

        history = service.load_thread_history(
            thread_id=argument,
            user_id=st.session_state.user_id,
        )
        st.session_state.thread_id = argument
        st.session_state.messages = history
        st.rerun()

    if command == "memory":
        unavailable = lakebase_required_message()
        if unavailable:
            return unavailable
        service = get_session_service()
        memories = service.list_user_memories(user_id=st.session_state.user_id)
        return format_memories(memories)

    if command == "summarize":
        agent = st.session_state.agent
        return agent.summarize(
            thread_id=st.session_state.thread_id,
            user_id=st.session_state.user_id,
        )

    return f"Unknown command `/{command}`. Use `/help` to see available commands."


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="PA-3 Chat", layout="centered")
    initialize_session_state()

    st.title("PA-3 Chat")
    if not st.session_state.agent.has_lakebase:
        st.warning(lakebase_required_message())
    render_messages()

    prompt = st.chat_input("Message")
    if not prompt:
        return

    command_output = handle_slash_command(prompt)
    if command_output is not None:
        append_message("user", prompt)
        with st.chat_message("user"):
            st.markdown(prompt)
        append_message("assistant", command_output)
        with st.chat_message("assistant"):
            st.markdown(command_output)
        return

    append_message("user", prompt)
    with st.chat_message("user"):
        st.markdown(prompt)

    agent = st.session_state.agent

    with st.chat_message("assistant"):
        placeholder = st.empty()
        text_parts = []

        try:
            for token in agent.stream(
                prompt,
                thread_id=st.session_state.thread_id,
                user_id=st.session_state.user_id,
                temperature=st.session_state.temperature,
            ):
                text_parts.append(token)
                placeholder.markdown("".join(text_parts) + "▌")

            final_text = "".join(text_parts)
            placeholder.markdown(final_text)
        except Exception as exc:
            final_text = f"Error generating response: {exc}"
            placeholder.error(final_text)

    append_message("assistant", final_text)


if __name__ == "__main__":
    main()
