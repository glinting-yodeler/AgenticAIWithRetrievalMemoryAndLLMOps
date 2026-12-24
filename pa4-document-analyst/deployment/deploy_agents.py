"""Bonus B — deploy via the databricks-agents SDK (deployment/deploy_agents.py).

TODO: Log + register the model (reuse the pattern from deploy.py), then call
`databricks.agents.deploy(model_name=..., model_version=...)` to provision the
serving endpoint AND the Review App in one call. Print the endpoint + review URL.
"""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointStateReady
from dotenv import load_dotenv
from mlflow.models.resources import (
    DatabricksApp,
    DatabricksServingEndpoint,
    DatabricksVectorSearchIndex,
)

from deployment.deploy import (
    MODEL_ARTIFACT_NAME,
    ROOT,
    _pip_requirements,
)

load_dotenv(ROOT / ".env", override=True)
DEPLOYMENT_TIMEOUT = timedelta(minutes=30)


def _configure_utf8_console() -> None:
    """Prevent MLflow's Unicode status icons from crashing Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise OSError(f"Missing required environment variable: {name}")
    return value


@dataclass(frozen=True)
class BonusBConfig:
    host: str
    catalog: str
    schema: str
    model_name: str
    endpoint_name: str
    experiment_name: str
    llm_endpoint: str
    embeddings_endpoint: str
    vector_endpoint: str
    vector_index: str
    mcp_server_url: str = ""
    mcp_app_name: str = ""
    secret_scope: str = "cs4603-deploy"
    mcp_token_secret_key: str = ""

    @property
    def runtime_environment(self) -> dict[str, str]:
        """Return non-secret runtime settings; auth is provisioned automatically."""
        environment = {
            "DATABRICKS_MODEL": self.llm_endpoint,
            "EMBEDDINGS_ENDPOINT": self.embeddings_endpoint,
            "VECTOR_SEARCH_ENDPOINT": self.vector_endpoint,
            "VECTOR_SEARCH_INDEX": self.vector_index,
        }
        if self.mcp_server_url:
            environment["MCP_SERVER_URL"] = self.mcp_server_url.rstrip("/")
            if self.mcp_token_secret_key:
                environment["MCP_SERVER_TOKEN"] = (
                    f"{{{{secrets/{self.secret_scope}/{self.mcp_token_secret_key}}}}}"
                )
            else:
                # Never set DATABRICKS_HOST/TOKEN here: security-variable overrides
                # disable Agent Framework automatic authentication passthrough.
                environment["MCP_DATABRICKS_HOST"] = self.host.rstrip("/")
        return environment


def _qualified_name(value: str, catalog: str, schema: str) -> str:
    parts = value.split(".")
    if len(parts) == 1:
        return f"{catalog}.{schema}.{value}"
    if len(parts) == 3 and all(parts):
        return value
    raise ValueError(
        "AGENTS_REGISTERED_MODEL_NAME must be a model leaf name or a "
        "three-level catalog.schema.model name"
    )


def _normalize_mcp_server_url(value: str) -> str:
    """Use the authenticated API route for a Databricks-hosted MCP App."""
    value = value.strip().rstrip("/")
    if not value:
        return ""
    parsed = urlsplit(value)
    if parsed.hostname and parsed.hostname.endswith(".databricksapps.com"):
        path = parsed.path.rstrip("/")
        if not path:
            path = "/api"
        value = urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ""))
    return value


def load_config(workspace: WorkspaceClient | None = None) -> BonusBConfig:
    # The local caller still authenticates to log/register/deploy. These values
    # are deliberately not included in the serving endpoint environment below.
    host = _require_env("DATABRICKS_HOST").rstrip("/")
    _require_env("DATABRICKS_TOKEN")
    catalog = _require_env("UC_CATALOG")
    schema = _require_env("UC_SCHEMA")
    llm_endpoint = _require_env("DATABRICKS_MODEL")
    embeddings_endpoint = _require_env("EMBEDDINGS_ENDPOINT")
    vector_endpoint = _require_env("VECTOR_SEARCH_ENDPOINT")
    vector_index = _require_env("VECTOR_SEARCH_INDEX")
    base_endpoint_name = _require_env("SERVING_ENDPOINT_NAME")
    mcp_server_url = _normalize_mcp_server_url(os.environ.get("MCP_SERVER_URL", ""))
    mcp_app_name = os.environ.get("MCP_DATABRICKS_APP_NAME", "").strip()
    secret_scope = os.environ.get("SECRET_SCOPE", "cs4603-deploy").strip()
    mcp_token_secret_key = os.environ.get("MCP_TOKEN_SECRET_KEY", "").strip()
    if mcp_server_url and not mcp_app_name:
        raise OSError(
            "MCP_DATABRICKS_APP_NAME is required with MCP_SERVER_URL so Agent "
            "Framework can provision automatic authentication to the app"
        )

    model_value = os.environ.get(
        "AGENTS_REGISTERED_MODEL_NAME",
        f"{base_endpoint_name.replace('-', '_')}_agents",
    )
    model_name = _qualified_name(model_value, catalog, schema)
    endpoint_name = os.environ.get("AGENTS_ENDPOINT_NAME", f"{base_endpoint_name}-agents")
    if not endpoint_name.strip():
        raise ValueError("AGENTS_ENDPOINT_NAME must be non-empty")

    configured_experiment = os.environ.get("AGENTS_MLFLOW_EXPERIMENT")
    if configured_experiment:
        experiment_name = configured_experiment
    else:
        client = workspace or WorkspaceClient()
        username = client.current_user.me().user_name
        if not username:
            raise RuntimeError(
                "Could not determine the Databricks user; set AGENTS_MLFLOW_EXPERIMENT"
            )
        experiment_name = f"/Users/{username}/pa4-document-analyst-agents"

    return BonusBConfig(
        host=host,
        catalog=catalog,
        schema=schema,
        model_name=model_name,
        endpoint_name=endpoint_name,
        experiment_name=experiment_name,
        llm_endpoint=llm_endpoint,
        embeddings_endpoint=embeddings_endpoint,
        vector_endpoint=vector_endpoint,
        vector_index=vector_index,
        mcp_server_url=mcp_server_url,
        mcp_app_name=mcp_app_name,
        secret_scope=secret_scope,
        mcp_token_secret_key=mcp_token_secret_key,
    )


def model_resources(config: BonusBConfig) -> list:
    """Declare resources used by the agent for automatic auth passthrough."""
    resources = [
        DatabricksServingEndpoint(endpoint_name=config.llm_endpoint),
        DatabricksVectorSearchIndex(index_name=config.vector_index),
    ]
    if config.mcp_server_url:
        if not config.mcp_app_name:
            raise ValueError("mcp_app_name is required when mcp_server_url is configured")
        resources.append(DatabricksApp(app_name=config.mcp_app_name))
    return resources


@contextmanager
def _portable_pyfunc_model_code_path():
    """Keep a Windows absolute path out of the Linux serving artifact metadata."""
    previous_cwd = Path.cwd()
    original_validator = mlflow.pyfunc._validate_and_get_model_code_path
    try:
        os.chdir(ROOT)

        def validate_and_make_relative(model_code_path: str, temp_dir: str) -> str:
            validated = Path(original_validator(model_code_path, temp_dir)).resolve()
            try:
                return validated.relative_to(ROOT).as_posix()
            except ValueError as exc:
                raise ValueError(
                    f"Model code must be inside repository root {ROOT}: {validated}"
                ) from exc

        mlflow.pyfunc._validate_and_get_model_code_path = validate_and_make_relative
        yield
    finally:
        mlflow.pyfunc._validate_and_get_model_code_path = original_validator
        os.chdir(previous_cwd)


def log_and_register_agent(config: BonusBConfig) -> tuple[str, str]:
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    experiment = mlflow.set_experiment(config.experiment_name)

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
    print(f"MLflow experiment: {config.experiment_name} ({experiment.experiment_id})")
    print(f"Unity Catalog agent model: {config.model_name}")
    print("Logging ChatAgent adapter with automatic-auth resource declarations ...")
    with mlflow.start_run(run_name="pa4-document-analyst-agents") as run:
        with _portable_pyfunc_model_code_path():
            model_info = mlflow.pyfunc.log_model(
                python_model="deployment/agent_chat.py",
                name=MODEL_ARTIFACT_NAME,
                code_paths=code_paths,
                pip_requirements=_pip_requirements(),
                input_example=input_example,
                resources=model_resources(config),
            )
        print(f"MLflow run ID: {run.info.run_id}")
        print(f"Logged model URI: {model_info.model_uri}")

    registered = mlflow.register_model(model_info.model_uri, config.model_name)
    version = str(registered.version)
    print(f"Registered {config.model_name} version {version}")
    return version, str(experiment.experiment_id)


def deploy_registered_agent(
    config: BonusBConfig,
    version: str,
    *,
    deploy_fn=None,
    get_deployments_fn=None,
    workspace: WorkspaceClient | None = None,
    wait_for_ready: bool = True,
) -> Any:
    # Keep this function safe to call independently of log_and_register_agent().
    # Otherwise MLflow may use the local sqlite store and fail to resolve the UC
    # model version during a deploy-only retry.
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")

    if deploy_fn is None:
        from databricks import agents

        deploy_fn = agents.deploy
        get_deployments_fn = agents.get_deployments

    try:
        deployment = deploy_fn(
            model_name=config.model_name,
            model_version=int(version),
            scale_to_zero=True,
            workload_size="Small",
            endpoint_name=config.endpoint_name,
            environment_vars=config.runtime_environment,
            deploy_feedback_model=False,
            description="CS4603 PA4 Document Analyst — Bonus B Agent Framework deployment",
        )
    except ValueError as exc:
        duplicate = (
            f"Endpoint {config.endpoint_name} already serves model "
            f"{config.model_name}, version {version}."
        )
        if duplicate not in str(exc) or get_deployments_fn is None:
            raise
        matches = [
            item
            for item in get_deployments_fn(config.model_name, int(version))
            if getattr(item, "endpoint_name", None) == config.endpoint_name
        ]
        if not matches:
            raise RuntimeError(
                "Databricks reported an existing deployment but it could not be read"
            ) from exc
        deployment = matches[0]
        print(
            f"Endpoint {config.endpoint_name!r} already serves version {version}; "
            "reusing the existing deployment."
        )

    if wait_for_ready:
        client = workspace or WorkspaceClient()
        endpoint = client.serving_endpoints.wait_get_serving_endpoint_not_updating(
            config.endpoint_name,
            timeout=DEPLOYMENT_TIMEOUT,
        )
        ready = getattr(getattr(endpoint, "state", None), "ready", None)
        if ready != EndpointStateReady.READY:
            value = getattr(ready, "value", ready)
            raise RuntimeError(f"Agent endpoint {config.endpoint_name!r} is not READY: {value!r}")

    if not getattr(deployment, "review_app_url", None):
        raise RuntimeError("agents.deploy() returned no Review App URL")
    return deployment


def print_deployment_summary(
    config: BonusBConfig,
    version: str,
    experiment_id: str,
    deployment: Any,
) -> None:
    experiment_url = f"{config.host}/ml/experiments/{experiment_id}"
    print(f"Agent model: {config.model_name} version {version}")
    print(f"Agent endpoint READY: {deployment.endpoint_name}")
    print(f"Endpoint URL: {deployment.endpoint_url}")
    print(f"Review App: {deployment.review_app_url}")
    print(f"MLflow experiment and feedback: {experiment_url}")
    print("\nSubmit these three Review App queries and rate each response:")
    print("1. What was the net income in 2023?")
    print("2. What is 15% of 2.4 billion?")
    print("3. What was the revenue in 2023, and what would a 10% increase look like?")
    print("Then open the MLflow experiment link and capture the feedback assessments.")


def _print_dry_run(config: BonusBConfig) -> None:
    resource_names = [resource.name for resource in model_resources(config)]
    print("Bonus B dry run passed; no model was logged or deployed.")
    print(f"Model: {config.model_name}")
    print(f"Endpoint: {config.endpoint_name}")
    print(f"Experiment: {config.experiment_name}")
    print(f"Automatic-auth resources: {', '.join(resource_names)}")
    print(f"Runtime environment keys: {', '.join(config.runtime_environment)}")
    assert "DATABRICKS_TOKEN" not in config.runtime_environment
    assert "DATABRICKS_HOST" not in config.runtime_environment
    if config.mcp_server_url:
        assert config.runtime_environment.get(
            "MCP_DATABRICKS_HOST"
        ) == config.host or config.runtime_environment.get("MCP_SERVER_TOKEN", "").startswith(
            "{{secrets/"
        )


def main() -> None:
    _configure_utf8_console()
    parser = argparse.ArgumentParser(description="Deploy PA4 with databricks-agents")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate configuration and resources without logging or deploying",
    )
    args = parser.parse_args()
    config = load_config()
    if args.dry_run:
        _print_dry_run(config)
        return

    version, experiment_id = log_and_register_agent(config)
    deployment = deploy_registered_agent(config, version)
    print_deployment_summary(config, version, experiment_id, deployment)
    return
    raise NotImplementedError("Bonus B: deploy with the databricks-agents SDK")


if __name__ == "__main__":
    main()
