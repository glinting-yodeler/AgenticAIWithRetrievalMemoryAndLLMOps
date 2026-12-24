"""Log, register, and safely deploy the RAG/Genie/UC multi-agent model."""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.core import Config
from databricks.sdk.errors import NotFound
from databricks.sdk.service.serving import EndpointStateReady
from mlflow.models.resources import (
    DatabricksFunction,
    DatabricksGenieSpace,
    DatabricksServingEndpoint,
    DatabricksTable,
    DatabricksVectorSearchIndex,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_CODE = ROOT / "ExtraCreditAssignment-1" / "deployment" / "agent_model_multi.py"
EXTRA_AGENT_CODE = ROOT / "ExtraCreditAssignment-1" / "agent"
GRAPH_MULTI_CODE = EXTRA_AGENT_CODE / "graph_multi.py"
GRAPH_UC_CODE = EXTRA_AGENT_CODE / "graph_uc.py"
MODEL_ARTIFACT_NAME = "agent"
DEPLOYMENT_TIMEOUT = timedelta(minutes=30)
CUSTOM_ENDPOINT_QUOTA = 2
UC_FUNCTION_NAMES = (
    "cs4603.default.growth_rate",
    "cs4603.default.percentage_change",
    "cs4603.default.compare_values",
    "cs4603.default.to_billions",
)
TABLE_NAMES = (
    "cs4603.default.meridian_segment_financials",
    "cs4603.default.meridian_income_statement",
)
REQUIRED_PACKAGES = (
    "mlflow",
    "langgraph",
    "langchain",
    "langchain-core",
    "databricks-langchain",
    "databricks-vectorsearch",
    "databricks-sdk",
    "unitycatalog-ai",
)


class EndpointQuotaBlocker(RuntimeError):
    """Raised before mutation when a new endpoint would exceed the quota."""


def _required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise OSError(f"Missing required configuration: {name}")
    return value


@dataclass(frozen=True)
class MultiDeploymentConfig:
    """Non-secret configuration for the multi-agent model and endpoint."""

    profile: str
    catalog: str
    schema: str
    llm_endpoint: str
    vector_endpoint: str
    vector_index: str
    genie_space_id: str
    experiment_name: str
    registered_model_name: str
    serving_endpoint_name: str

    @property
    def model_name(self) -> str:
        if self.registered_model_name.count(".") == 0:
            return f"{self.catalog}.{self.schema}.{self.registered_model_name}"
        if self.registered_model_name.count(".") == 2:
            return self.registered_model_name
        raise ValueError("EC_MULTI_REGISTERED_MODEL_NAME must be a leaf or three-level name")

    @property
    def runtime_environment(self) -> dict[str, str]:
        return {
            "EC_LLM_ENDPOINT": self.llm_endpoint,
            "EC_VECTOR_SEARCH_ENDPOINT": self.vector_endpoint,
            "EC_VECTOR_SEARCH_INDEX": self.vector_index,
            "EC_GENIE_SPACE_ID": self.genie_space_id,
        }


def load_config(
    workspace: WorkspaceClient | None = None,
) -> MultiDeploymentConfig:
    """Load multi-agent settings without exposing credential material."""

    profile = os.environ.get("DATABRICKS_CONFIG_PROFILE", "DEFAULT").strip() or "DEFAULT"
    catalog = _required("EC_CATALOG")
    schema = _required("EC_SCHEMA")
    client = workspace or WorkspaceClient(profile=profile)
    experiment = os.environ.get("EC_MULTI_EXPERIMENT_NAME", "").strip()
    if not experiment:
        user_name = client.current_user.me().user_name
        experiment = f"/Users/{user_name}/pa4-extra-credit-multi-agent"
    return MultiDeploymentConfig(
        profile=profile,
        catalog=catalog,
        schema=schema,
        llm_endpoint=_required("EC_LLM_ENDPOINT"),
        vector_endpoint=_required("EC_VECTOR_SEARCH_ENDPOINT"),
        vector_index=_required("EC_VECTOR_SEARCH_INDEX"),
        genie_space_id=_required("EC_GENIE_SPACE_ID"),
        experiment_name=experiment,
        registered_model_name=os.environ.get(
            "EC_MULTI_REGISTERED_MODEL_NAME",
            "document_analyst_multi",
        ).strip(),
        serving_endpoint_name=os.environ.get(
            "EC_MULTI_SERVING_ENDPOINT_NAME",
            "ibrahim-document-analyst-multi",
        ).strip(),
    )


def model_resources(config: MultiDeploymentConfig) -> list:
    """Declare every resource needed for automatic authorization."""

    return [
        DatabricksServingEndpoint(endpoint_name=config.llm_endpoint),
        DatabricksVectorSearchIndex(index_name=config.vector_index),
        *[DatabricksFunction(function_name=function_name) for function_name in UC_FUNCTION_NAMES],
        DatabricksGenieSpace(genie_space_id=config.genie_space_id),
        *[DatabricksTable(table_name=table_name) for table_name in TABLE_NAMES],
    ]


def _pip_requirements() -> list[str]:
    requirements = []
    for package in REQUIRED_PACKAGES:
        try:
            requirements.append(f"{package}=={version(package)}")
        except PackageNotFoundError as exc:
            raise RuntimeError(f"Required deployment package is missing: {package}") from exc
    return requirements


@contextmanager
def _portable_pyfunc_model_code_path():
    previous_cwd = Path.cwd()
    original_validator = mlflow.pyfunc._validate_and_get_model_code_path
    try:
        os.chdir(ROOT)

        def validate_and_make_relative(model_code_path: str, temp_dir: str) -> str:
            validated = Path(original_validator(model_code_path, temp_dir)).resolve()
            return validated.relative_to(ROOT).as_posix()

        mlflow.pyfunc._validate_and_get_model_code_path = validate_and_make_relative
        yield
    finally:
        mlflow.pyfunc._validate_and_get_model_code_path = original_validator
        os.chdir(previous_cwd)


def custom_endpoints(workspace: Any) -> list[str]:
    """List user-created endpoints; foundation endpoints do not consume quota."""

    return sorted(
        endpoint.name
        for endpoint in workspace.serving_endpoints.list()
        if endpoint.name and not endpoint.name.startswith("databricks-")
    )


def deployment_capacity(
    config: MultiDeploymentConfig,
    workspace: Any,
) -> tuple[list[str], bool]:
    """Return current custom endpoints and whether target creation is allowed."""

    endpoints = custom_endpoints(workspace)
    available = config.serving_endpoint_name in endpoints or len(endpoints) < CUSTOM_ENDPOINT_QUOTA
    return endpoints, available


def preflight(config: MultiDeploymentConfig, workspace: Any) -> dict[str, object]:
    """Read and validate all resources without mutating cloud state."""

    if (config.catalog, config.schema) != ("cs4603", "default"):
        raise ValueError("Multi-agent deployment is scoped to cs4603.default")
    if not config.serving_endpoint_name:
        raise ValueError("EC_MULTI_SERVING_ENDPOINT_NAME must not be blank")
    for function_name in UC_FUNCTION_NAMES:
        workspace.functions.get(function_name)
    table_metadata = [workspace.tables.get(name) for name in TABLE_NAMES]
    workspace.serving_endpoints.get(config.llm_endpoint)
    workspace.vector_search_indexes.get_index(config.vector_index)
    space = workspace.genie.get_space(config.genie_space_id)
    endpoints, capacity = deployment_capacity(config, workspace)
    resources = model_resources(config)
    summary = {
        "model": config.model_name,
        "target_endpoint": config.serving_endpoint_name,
        "custom_endpoints": endpoints,
        "custom_endpoint_count": len(endpoints),
        "endpoint_capacity_available": capacity,
        "genie_space_id": space.space_id,
        "tables": [
            {
                "name": f"{table.catalog_name}.{table.schema_name}.{table.name}",
                "owner": table.owner,
                "format": str(
                    getattr(
                        table.data_source_format,
                        "value",
                        table.data_source_format,
                    )
                ),
            }
            for table in table_metadata
        ],
        "resources": [resource.name for resource in resources],
    }
    print("Multi-agent preflight passed; no cloud resources were mutated.")
    print(summary)
    assert "DATABRICKS_TOKEN" not in config.runtime_environment
    assert "DATABRICKS_HOST" not in config.runtime_environment
    return summary


def log_and_register(
    config: MultiDeploymentConfig,
) -> tuple[str, str, str]:
    """Log the lazy ChatAgent and register a new UC model version."""

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    experiment = mlflow.set_experiment(config.experiment_name)
    code_paths = [
        str(ROOT / "agent"),
        str(ROOT / "rag"),
        str(GRAPH_MULTI_CODE),
        str(GRAPH_UC_CODE),
    ]
    for path in [MODEL_CODE, *map(Path, code_paths)]:
        if not Path(path).exists():
            raise FileNotFoundError(f"Required model file is missing: {path}")
    os.environ.update(config.runtime_environment)
    input_example = {
        "messages": [
            {
                "role": "user",
                "content": "Rank Meridian's FY2023 segments by revenue.",
            }
        ]
    }
    print(f"MLflow experiment: {config.experiment_name}")
    print(f"Unity Catalog model: {config.model_name}")
    with mlflow.start_run(run_name="pa4-extra-credit-multi-agent") as run:
        with _portable_pyfunc_model_code_path():
            model_info = mlflow.pyfunc.log_model(
                python_model=MODEL_CODE.relative_to(ROOT).as_posix(),
                name=MODEL_ARTIFACT_NAME,
                code_paths=code_paths,
                pip_requirements=_pip_requirements(),
                input_example=input_example,
                resources=model_resources(config),
            )
        run_id = run.info.run_id
        print(f"MLflow run ID: {run_id}")
        print(f"Logged model URI: {model_info.model_uri}")
    registered = mlflow.register_model(model_info.model_uri, config.model_name)
    model_version = str(registered.version)
    print(f"Registered {config.model_name} version {model_version}")
    return run_id, model_version, str(experiment.experiment_id)


def deploy(
    config: MultiDeploymentConfig,
    model_version: str,
    workspace: Any,
):
    """Deploy only when quota permits; never delete or replace another endpoint."""

    endpoints, capacity = deployment_capacity(config, workspace)
    if not capacity:
        raise EndpointQuotaBlocker(
            "Custom endpoint quota is full. Existing endpoints: "
            f"{', '.join(endpoints)}. No endpoint was deleted or replaced."
        )
    try:
        existing = workspace.serving_endpoints.get(config.serving_endpoint_name)
    except NotFound:
        existing = None
    if existing is not None:
        served = [
            getattr(entity, "entity_name", None)
            for entity in (getattr(existing.config, "served_entities", None) or [])
        ]
        incompatible = [name for name in served if name and name != config.model_name]
        if incompatible:
            raise RuntimeError(
                f"Endpoint {config.serving_endpoint_name!r} serves another "
                f"model: {', '.join(incompatible)}"
            )

    from databricks import agents
    from databricks.agents import deployments as agent_deployments

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(config.experiment_name)
    print(
        f"Deploying {config.model_name} version {model_version} "
        f"to {config.serving_endpoint_name} ..."
    )
    original_workspace_client = agent_deployments.WorkspaceClient
    original_ai_gateway_factory = agent_deployments._create_ai_gateway_config
    agent_deployments.WorkspaceClient = lambda *args, **kwargs: workspace
    agent_deployments._create_ai_gateway_config = lambda model_name: None
    try:
        deployment = agents.deploy(
            model_name=config.model_name,
            model_version=int(model_version),
            endpoint_name=config.serving_endpoint_name,
            scale_to_zero=True,
            workload_size="Small",
            environment_vars=config.runtime_environment,
            deploy_feedback_model=False,
            description="CS4603 Meridian RAG, Genie, and UC Function multi-agent",
        )
    except TimeoutError as exc:
        try:
            workspace.serving_endpoints.get(config.serving_endpoint_name)
        except NotFound:
            raise RuntimeError(
                "Agent Framework timed out and the endpoint was not created"
            ) from exc
        print(
            "The create response timed out, but the endpoint exists; "
            "continuing with readiness polling."
        )
        deployment = None
    finally:
        agent_deployments.WorkspaceClient = original_workspace_client
        agent_deployments._create_ai_gateway_config = original_ai_gateway_factory

    endpoint = workspace.serving_endpoints.wait_get_serving_endpoint_not_updating(
        config.serving_endpoint_name,
        timeout=DEPLOYMENT_TIMEOUT,
    )
    ready = getattr(getattr(endpoint, "state", None), "ready", None)
    if ready != EndpointStateReady.READY:
        raise RuntimeError(
            f"Endpoint is not READY: {getattr(ready, 'value', ready)!r}"
        )
    print(f"Endpoint READY: {config.serving_endpoint_name}")
    return deployment


def test_endpoint(
    config: MultiDeploymentConfig,
    workspace: Any,
) -> list[dict[str, object]]:
    """Run the four required deployed multi-agent route questions."""

    queries = [
        ("genie", "Rank Meridian's FY2023 segments by revenue."),
        ("rag", "What risks did Meridian cite for its Automobile segment?"),
        ("uc_tools", "Calculate the percentage change from 100 to 125."),
        (
            "combined",
            "Take Meridian's highest-revenue FY2023 segment and project its "
            "revenue after 3 years of 8% compound growth.",
        ),
    ]
    results = []
    for route, question in queries:
        response = workspace.api_client.do(
            "POST",
            f"/serving-endpoints/{config.serving_endpoint_name}/invocations",
            body={"messages": [{"role": "user", "content": question}]},
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )
        result = {"route": route, "question": question, "response": response}
        results.append(result)
        print(result)
    return results


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-register", action="store_true")
    parser.add_argument("--deploy", action="store_true")
    parser.add_argument("--model-version")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    workspace = WorkspaceClient(
        config=Config(
            profile=os.getenv("DATABRICKS_CONFIG_PROFILE", "DEFAULT"),
            retry_timeout_seconds=30,
            http_timeout_seconds=120,
        )
    )
    config = load_config(workspace)
    preflight(config, workspace)
    if args.dry_run and not any((args.log_register, args.deploy, args.test)):
        return
    model_version = args.model_version
    if args.log_register:
        _, model_version, _ = log_and_register(config)
    if args.deploy:
        if not model_version:
            raise ValueError("--model-version is required for deployment")
        deploy(config, model_version, workspace)
    if args.test:
        test_endpoint(config, workspace)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Multi-agent deployment operation failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
