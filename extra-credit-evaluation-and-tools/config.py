"""Environment-based configuration for Extra-Credit Assignment 1."""

from __future__ import annotations

import os
from collections.abc import Iterable

CATALOG = os.getenv("EC_CATALOG", "")
SCHEMA = os.getenv("EC_SCHEMA", "")
LLM_ENDPOINT = os.getenv("EC_LLM_ENDPOINT", "")
VECTOR_SEARCH_ENDPOINT = os.getenv("EC_VECTOR_SEARCH_ENDPOINT", "")
VECTOR_SEARCH_INDEX = os.getenv("EC_VECTOR_SEARCH_INDEX", "")
GENIE_SPACE_ID = os.getenv("EC_GENIE_SPACE_ID", "")
EXPERIMENT_NAME = os.getenv("EC_EXPERIMENT_NAME", "")
REGISTERED_MODEL_NAME = os.getenv("EC_REGISTERED_MODEL_NAME", "")
SERVING_ENDPOINT_NAME = os.getenv("EC_SERVING_ENDPOINT_NAME", "")

SETTINGS = {
    "catalog": CATALOG,
    "schema": SCHEMA,
    "llm_endpoint": LLM_ENDPOINT,
    "vector_search_endpoint": VECTOR_SEARCH_ENDPOINT,
    "vector_search_index": VECTOR_SEARCH_INDEX,
    "genie_space_id": GENIE_SPACE_ID,
    "experiment_name": EXPERIMENT_NAME,
    "registered_model_name": REGISTERED_MODEL_NAME,
    "serving_endpoint_name": SERVING_ENDPOINT_NAME,
}


def missing_config(required: Iterable[str]) -> list[str]:
    """Return missing setting names without displaying configuration values."""
    requested = list(required)
    unknown = sorted(set(requested) - SETTINGS.keys())
    if unknown:
        raise KeyError(f"Unknown configuration setting(s): {', '.join(unknown)}")
    return [name for name in requested if not SETTINGS[name]]


def validate_config(required: Iterable[str]) -> None:
    """Raise a value-free error naming any missing required settings."""
    missing = missing_config(required)
    if missing:
        raise ValueError(f"Missing required configuration: {', '.join(missing)}")
