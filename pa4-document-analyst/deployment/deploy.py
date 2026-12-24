"""Log, register, and serve the Document Analyst (Tasks 2.2 + 2.3).

Run:  uv run python deployment/deploy.py

TODO:
  - `log_and_register()`: set registry uri to 'databricks-uc', log the model via
    `mlflow.langchain.log_model(lc_model="deployment/agent_model.py", name=...,
    code_paths=[...], pip_requirements=[...], input_example={...})`, then
    `mlflow.register_model(...)` into $UC_CATALOG.$UC_SCHEMA.<model>.
  - `create_or_update_endpoint(uc_name, version)`: create/update a Model Serving
    endpoint with `WorkspaceClient().serving_endpoints`, workload_size='Small',
    scale_to_zero_enabled=True, and environment_vars supplied as secret refs
    ({{secrets/cs4603-deploy/...}}). Wait for READY and print the URL.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput,
    EndpointStateReady,
    ServedEntityInput,
)
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
MODEL_ARTIFACT_NAME = "agent"
DEFAULT_ENDPOINT_NAME = "document-analyst"
DEFAULT_SECRET_SCOPE = "cs4603-deploy"
DEPLOYMENT_TIMEOUT = timedelta(minutes=30)
SECRET_KEYS = ("DATABRICKS_HOST", "DATABRICKS_TOKEN", "DATABRICKS_MODEL")
REQUIRED_PACKAGES = (
    "mlflow",
    "langgraph",
    "langchain",
    "langchain-core",
    "langchain-openai",
    "databricks-langchain",
    "databricks-mcp",
    "databricks-vectorsearch",
    "databricks-sdk",
    "langchain-mcp-adapters",
    "mcp",
    "openai",
    "python-dotenv",
)


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise OSError(f"Missing required environment variable: {name}")
    return value


def _pip_requirements() -> list[str]:
    """Pin the serving environment to the package versions tested locally."""
    return [f"{package}=={version(package)}" for package in REQUIRED_PACKAGES]


def _registered_model_name() -> str:
    configured = os.environ.get("REGISTERED_MODEL_NAME")
    if configured:
        return configured
    endpoint_name = os.environ.get("SERVING_ENDPOINT_NAME", DEFAULT_ENDPOINT_NAME)
    return endpoint_name.replace("-", "_")


def _experiment_name(client: WorkspaceClient) -> str:
    configured = os.environ.get("MLFLOW_EXPERIMENT")
    if configured:
        return configured
    username = client.current_user.me().user_name
    if not username:
        raise RuntimeError(
            "Could not determine the current Databricks user. Set MLFLOW_EXPERIMENT."
        )
    return f"/Users/{username}/pa4-document-analyst"


@contextmanager
def _portable_model_code_path():
    """Prevent Windows absolute paths from being stored in MLflow model metadata."""
    previous_cwd = Path.cwd()
    logging_module = None
    original_validator = None
    try:
        os.chdir(ROOT)
        if os.name == "nt":
            from mlflow.langchain.utils import logging as logging_module

            original_validator = logging_module._validate_and_get_model_code_path

            def validate_and_make_relative(model_code_path: str, temp_dir: str) -> str:
                validated = Path(original_validator(model_code_path, temp_dir)).resolve()
                try:
                    return validated.relative_to(ROOT).as_posix()
                except ValueError as exc:
                    raise ValueError(
                        f"Model code must be inside the repository root {ROOT}: {validated}"
                    ) from exc

            logging_module._validate_and_get_model_code_path = validate_and_make_relative
        yield
    finally:
        if logging_module is not None and original_validator is not None:
            logging_module._validate_and_get_model_code_path = original_validator
        os.chdir(previous_cwd)


def log_and_register() -> tuple[str, str]:
    catalog = _require_env("UC_CATALOG")
    schema = _require_env("UC_SCHEMA")
    uc_name = f"{catalog}.{schema}.{_registered_model_name()}"

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    experiment = _experiment_name(WorkspaceClient())
    mlflow.set_experiment(experiment)

    code_paths = [
        str(ROOT / "agent"),
        str(ROOT / "rag"),
        str(ROOT / "tools"),
        str(ROOT / "config.py"),
    ]
    for code_path in code_paths:
        if not Path(code_path).exists():
            raise FileNotFoundError(f"Required model code path is missing: {code_path}")

    input_example = {
        "messages": [
            {
                "role": "user",
                "content": "What was Meridian's net revenue in FY2023?",
            }
        ]
    }
    print(f"MLflow experiment: {experiment}")
    print(f"Unity Catalog model: {uc_name}")
    print("Logging the portable model artifact; dependency inspection can take several minutes ...")
    with mlflow.start_run(run_name="pa4-document-analyst") as run:
        with _portable_model_code_path():
            model_info = mlflow.langchain.log_model(
                lc_model="deployment/agent_model.py",
                name=MODEL_ARTIFACT_NAME,
                code_paths=code_paths,
                pip_requirements=_pip_requirements(),
                input_example=input_example,
            )
        print(f"MLflow run ID: {run.info.run_id}")
        print(f"Logged model URI: {model_info.model_uri}")

    registered = mlflow.register_model(model_info.model_uri, uc_name)
    registered_version = str(registered.version)
    print(f"Registered {uc_name} version {registered_version}")
    return uc_name, registered_version
    raise NotImplementedError("Task 2.2: log + register the model in Unity Catalog")


def create_or_update_endpoint(uc_name: str, version: str) -> str:
    if not uc_name or uc_name.count(".") != 2:
        raise ValueError("uc_name must be a three-level Unity Catalog model name")
    if not str(version).strip():
        raise ValueError("version must be a non-empty registered model version")

    endpoint_name = _require_env("SERVING_ENDPOINT_NAME")
    host = _require_env("DATABRICKS_HOST").rstrip("/")
    vector_endpoint = _require_env("VECTOR_SEARCH_ENDPOINT")
    vector_index = _require_env("VECTOR_SEARCH_INDEX")
    embeddings_endpoint = _require_env("EMBEDDINGS_ENDPOINT")
    secret_scope = os.environ.get("SECRET_SCOPE", DEFAULT_SECRET_SCOPE)

    client = WorkspaceClient()
    available_secret_keys = {
        secret.key for secret in client.secrets.list_secrets(secret_scope) if secret.key
    }
    missing_secret_keys = set(SECRET_KEYS) - available_secret_keys
    if missing_secret_keys:
        raise RuntimeError(
            f"Secret scope {secret_scope!r} is missing required keys: "
            f"{', '.join(sorted(missing_secret_keys))}"
        )

    environment_vars = {
        key: f"{{{{secrets/{secret_scope}/{key}}}}}" for key in SECRET_KEYS
    }
    environment_vars.update(
        {
            "VECTOR_SEARCH_ENDPOINT": vector_endpoint,
            "VECTOR_SEARCH_INDEX": vector_index,
            "EMBEDDINGS_ENDPOINT": embeddings_endpoint,
        }
    )
    mcp_server_url = os.environ.get("MCP_SERVER_URL", "").strip()
    if mcp_server_url:
        environment_vars["MCP_SERVER_URL"] = mcp_server_url.rstrip("/")
    served_entity = ServedEntityInput(
        entity_name=uc_name,
        entity_version=str(version),
        workload_size="Small",
        scale_to_zero_enabled=True,
        environment_vars=environment_vars,
    )

    try:
        client.serving_endpoints.get(endpoint_name)
    except NotFound:
        print(f"Creating serving endpoint {endpoint_name!r} ...")
        endpoint = client.serving_endpoints.create_and_wait(
            name=endpoint_name,
            config=EndpointCoreConfigInput(
                name=endpoint_name,
                served_entities=[served_entity],
            ),
            timeout=DEPLOYMENT_TIMEOUT,
        )
    else:
        print(f"Updating serving endpoint {endpoint_name!r} ...")
        endpoint = client.serving_endpoints.update_config_and_wait(
            name=endpoint_name,
            served_entities=[served_entity],
            timeout=DEPLOYMENT_TIMEOUT,
        )

    ready_state = getattr(getattr(endpoint, "state", None), "ready", None)
    if ready_state != EndpointStateReady.READY:
        state_value = getattr(ready_state, "value", ready_state)
        raise RuntimeError(
            f"Endpoint {endpoint_name!r} finished updating but is not READY "
            f"(state={state_value!r}). Check the endpoint build logs."
        )

    endpoint_url = f"{host}/serving-endpoints/{endpoint_name}/invocations"
    print(f"Endpoint READY: {endpoint_name}")
    print(f"Endpoint URL: {endpoint_url}")
    return endpoint_url
    raise NotImplementedError("Task 2.3: create/update the serving endpoint")


if __name__ == "__main__":
    name, ver = log_and_register()
    create_or_update_endpoint(name, ver)
