import os
import asyncio
import sys
from collections.abc import AsyncIterator, Coroutine, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, TypeVar

import nest_asyncio
from databricks_langchain.checkpoint import AsyncCheckpointSaver
from databricks_langchain.store import AsyncDatabricksStore
from dotenv import load_dotenv


DEFAULT_EMBEDDING_ENDPOINT = "databricks-gte-large-en"
DEFAULT_EMBEDDING_DIMS = 1024
T = TypeVar("T")
_ASYNC_BRIDGE_READY = False


@dataclass(frozen=True)
class LakebaseConfig:
    autoscaling_endpoint: str
    embedding_endpoint: str = DEFAULT_EMBEDDING_ENDPOINT
    embedding_dims: int = DEFAULT_EMBEDDING_DIMS

    @property
    def description(self) -> str:
        return self.autoscaling_endpoint


def init_lakebase_config() -> LakebaseConfig:
    load_dotenv()

    autoscaling_endpoint = os.getenv("LAKEBASE_AUTOSCALING_ENDPOINT", "").strip()
    if not autoscaling_endpoint:
        raise ValueError(
            "LAKEBASE_AUTOSCALING_ENDPOINT is missing. Run quickstart or set it in .env "
            "to the Lakebase Autoscaling endpoint for your project and branch."
        )

    embedding_endpoint = (
        os.getenv("DATABRICKS_EMBEDDING_ENDPOINT", "").strip() or DEFAULT_EMBEDDING_ENDPOINT
    )

    return LakebaseConfig(
        autoscaling_endpoint=autoscaling_endpoint,
        embedding_endpoint=embedding_endpoint,
        embedding_dims=DEFAULT_EMBEDDING_DIMS,
    )


def get_lakebase_access_error_message(endpoint: str) -> str:
    return (
        f"Could not access Lakebase Autoscaling endpoint '{endpoint}'. "
        "Check that .env contains the correct LAKEBASE_AUTOSCALING_ENDPOINT, "
        "the active Databricks CLI profile is authenticated, your account has Lakebase "
        "permissions, and the project and branch shown in the Lakebase UI match this endpoint."
    )


@asynccontextmanager
async def lakebase_context(config: LakebaseConfig):
    checkpointer = AsyncCheckpointSaver(
        autoscaling_endpoint=config.autoscaling_endpoint,
    )
    store = AsyncDatabricksStore(
        autoscaling_endpoint=config.autoscaling_endpoint,
        embedding_endpoint=config.embedding_endpoint,
        embedding_dims=config.embedding_dims,
        embedding_fields=["memory_text"],
    )

    await checkpointer.__aenter__()
    try:
        await store.__aenter__()
        try:
            await checkpointer.setup()
            await store.setup()
            yield checkpointer, store
        finally:
            await _close_async_resource(store)
    finally:
        await _close_async_resource(checkpointer)


def run_async(coroutine: Coroutine[Any, Any, T]) -> T:
    _ensure_async_bridge()
    loop = _get_event_loop()
    return loop.run_until_complete(coroutine)


def iterate_async(async_iterator: AsyncIterator[T]) -> Iterator[T]:
    iterator = async_iterator.__aiter__()
    exhausted = False

    try:
        while True:
            try:
                yield run_async(iterator.__anext__())
            except StopAsyncIteration:
                exhausted = True
                break
    finally:
        if not exhausted:
            aclose = getattr(iterator, "aclose", None)
            if aclose is not None:
                run_async(aclose())


def _ensure_async_bridge() -> None:
    global _ASYNC_BRIDGE_READY
    if not _ASYNC_BRIDGE_READY:
        if sys.platform.startswith("win"):
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
            _replace_incompatible_windows_loop()
        nest_asyncio.apply()
        _ASYNC_BRIDGE_READY = True


def _get_event_loop() -> asyncio.AbstractEventLoop:
    try:
        return asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop


def _replace_incompatible_windows_loop() -> None:
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        return

    if "Proactor" not in type(loop).__name__ or loop.is_running():
        return

    loop.close()
    asyncio.set_event_loop(asyncio.new_event_loop())


async def _close_async_resource(resource: Any) -> None:
    await _cancel_background_batch_task(resource)

    if hasattr(resource, "__aexit__"):
        await resource.__aexit__(None, None, None)
        return

    close = getattr(resource, "aclose", None) or getattr(resource, "close", None)
    if close is None:
        return

    result = close()
    if hasattr(result, "__await__"):
        await result


async def _cancel_background_batch_task(resource: Any) -> None:
    task = getattr(resource, "_task", None)
    if task is None or task.done():
        return

    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
