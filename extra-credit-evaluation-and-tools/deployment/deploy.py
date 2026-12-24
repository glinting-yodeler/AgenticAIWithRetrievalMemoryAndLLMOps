"""Log, register, deploy, and test the UC-function PA4 agent."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.core import Config
from databricks.sdk.errors import NotFound
from databricks.sdk.service.serving import EndpointStateReady
from mlflow.models.resources import (
    DatabricksFunction,
    DatabricksServingEndpoint,
    DatabricksVectorSearchIndex,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_CODE = ROOT / "ExtraCreditAssignment-1" / "deployment" / "agent_model_uc.py"
GRAPH_CODE = ROOT / "ExtraCreditAssignment-1" / "agent" / "graph_uc.py"
MODEL_ARTIFACT_NAME = "agent"
DEPLOYMENT_TIMEOUT = timedelta(minutes=30)
CONTROL_PLANE_RETRY_TIMEOUT_SECONDS = 30
CONTROL_PLANE_HTTP_TIMEOUT_SECONDS = 2 * 60
UC_FUNCTION_NAMES = (
    "cs4603.default.growth_rate",
    "cs4603.default.percentage_change",
    "cs4603.default.compare_values",
    "cs4603.default.to_billions",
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


def _required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise OSError(f"Missing required configuration: {name}")
    return value


@dataclass(frozen=True)
class DeploymentConfig:
    profile: str
    catalog: str
    schema: str
    llm_endpoint: str
    vector_endpoint: str
    vector_index: str
    experiment_name: str
    registered_model_name: str
    serving_endpoint_name: str

    @property
    def model_name(self) -> str:
        value = self.registered_model_name
        if value.count(".") == 0:
            return f"{self.catalog}.{self.schema}.{value}"
        if value.count(".") == 2:
            return value
        raise ValueError("EC_REGISTERED_MODEL_NAME must be a leaf or three-level name")

    @property
    def runtime_environment(self) -> dict[str, str]:
        return {
            "EC_LLM_ENDPOINT": self.llm_endpoint,
            "EC_VECTOR_SEARCH_ENDPOINT": self.vector_endpoint,
            "EC_VECTOR_SEARCH_INDEX": self.vector_index,
        }


def load_config(workspace: WorkspaceClient | None = None) -> DeploymentConfig:
    profile = os.environ.get("DATABRICKS_CONFIG_PROFILE", "DEFAULT").strip() or "DEFAULT"
    catalog = _required("EC_CATALOG")
    schema = _required("EC_SCHEMA")
    client = workspace or WorkspaceClient(profile=profile)
    experiment = os.environ.get("EC_EXPERIMENT_NAME", "").strip()
    if not experiment:
        user_name = client.current_user.me().user_name
        experiment = f"/Users/{user_name}/pa4-extra-credit-uc-agent"
    return DeploymentConfig(
        profile=profile,
        catalog=catalog,
        schema=schema,
        llm_endpoint=_required("EC_LLM_ENDPOINT"),
        vector_endpoint=_required("EC_VECTOR_SEARCH_ENDPOINT"),
        vector_index=_required("EC_VECTOR_SEARCH_INDEX"),
        experiment_name=experiment,
        registered_model_name=os.environ.get(
            "EC_REGISTERED_MODEL_NAME", "document_analyst_uc"
        ).strip(),
        serving_endpoint_name=os.environ.get(
            "EC_SERVING_ENDPOINT_NAME", "ibrahim-document-analyst-uc"
        ).strip(),
    )


def model_resources(config: DeploymentConfig) -> list:
    """Declare dependencies used for scoped automatic authorization."""

    return [
        DatabricksServingEndpoint(endpoint_name=config.llm_endpoint),
        DatabricksVectorSearchIndex(index_name=config.vector_index),
        *[
            DatabricksFunction(function_name=function_name)
            for function_name in UC_FUNCTION_NAMES
        ],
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


def _load_graph_module():
    spec = importlib.util.spec_from_file_location("pa4_graph_uc_preflight", GRAPH_CODE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {GRAPH_CODE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def preflight(config: DeploymentConfig, workspace: WorkspaceClient) -> None:
    """Validate graph dependencies and endpoint scope without cloud mutation."""

    if not config.serving_endpoint_name:
        raise ValueError("EC_SERVING_ENDPOINT_NAME must not be blank")
    if config.model_name.count(".") != 2:
        raise ValueError("Registered model name must be fully qualified")
    for function_name in UC_FUNCTION_NAMES:
        workspace.functions.get(function_name)
    workspace.serving_endpoints.get(config.llm_endpoint)
    workspace.vector_search_indexes.get_index(config.vector_index)

    os.environ.update(config.runtime_environment)
    module = _load_graph_module()
    tools = module.load_uc_tools(workspace_client=workspace)
    if len(tools) != 4:
        raise RuntimeError("UCFunctionToolkit did not expose all four functions")
    module.build_uc_graph(workspace_client=workspace)

    try:
        endpoint = workspace.serving_endpoints.get(config.serving_endpoint_name)
    except NotFound:
        endpoint_state = "does not exist (safe to create)"
    else:
        served = [
            getattr(entity, "entity_name", None)
            for entity in (getattr(endpoint.config, "served_entities", None) or [])
        ]
        incompatible = [name for name in served if name and name != config.model_name]
        if incompatible:
            raise RuntimeError(
                f"Endpoint {config.serving_endpoint_name!r} already serves "
                f"a different model: {', '.join(incompatible)}"
            )
        endpoint_state = "exists and is scoped to the configured UC model"

    resource_names = [resource.name for resource in model_resources(config)]
    print("Preflight passed; no cloud resources were mutated.")
    print(f"Model: {config.model_name}")
    print(f"Endpoint: {config.serving_endpoint_name} ({endpoint_state})")
    print(f"Experiment: {config.experiment_name}")
    print(f"Declared resources: {', '.join(resource_names)}")
    print(f"Runtime environment keys: {', '.join(config.runtime_environment)}")
    assert "DATABRICKS_TOKEN" not in config.runtime_environment
    assert "DATABRICKS_HOST" not in config.runtime_environment


def log_and_register(config: DeploymentConfig) -> tuple[str, str, str]:
    """Log the ChatAgent and register one Unity Catalog model version."""

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    experiment = mlflow.set_experiment(config.experiment_name)
    input_example = {
        "messages": [
            {
                "role": "user",
                "content": "Calculate the percentage change from 100 to 125.",
            }
        ]
    }
    code_paths = [
        str(ROOT / "agent"),
        str(ROOT / "rag"),
        str(GRAPH_CODE),
    ]
    for path in [MODEL_CODE, *map(Path, code_paths)]:
        if not Path(path).exists():
            raise FileNotFoundError(f"Required model file is missing: {path}")

    os.environ.update(config.runtime_environment)
    print(f"MLflow experiment: {config.experiment_name} ({experiment.experiment_id})")
    print(f"Unity Catalog model: {config.model_name}")
    with mlflow.start_run(run_name="pa4-extra-credit-uc-agent") as run:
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


def deploy(config: DeploymentConfig, model_version: str, workspace: WorkspaceClient):
    """Deploy one registered version using Agent Framework automatic auth."""

    from databricks import agents
    from databricks.agents import deployments as agent_deployments

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(config.experiment_name)
    print(
        f"Deploying {config.model_name} version {model_version} "
        f"to {config.serving_endpoint_name} ..."
    )
    # agents.deploy() otherwise creates a fresh WorkspaceClient and can mask a
    # concrete quota response behind five minutes of retries. Reuse the already
    # authenticated, explicitly configured client with a bounded retry window.
    original_workspace_client = agent_deployments.WorkspaceClient
    original_ai_gateway_factory = agent_deployments._create_ai_gateway_config
    agent_deployments.WorkspaceClient = lambda *args, **kwargs: workspace
    # databricks-agents currently enables an inference table automatically.
    # Part 1 does not create Delta tables, and the implicit AI Gateway setup can
    # block endpoint creation. Automatic authorization still comes from the
    # Databricks resources recorded in the MLflow model.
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
            description="CS4603 PA4 extra credit: UC-function Document Analyst",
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


def test_endpoint(config: DeploymentConfig, workspace: WorkspaceClient) -> list[dict]:
    """Run the required canonical and direct calculation endpoint queries."""

    queries = [
        (
            "canonical",
            "What was Meridian's FY2023 net revenue, and what would it be after "
            "3 years of 8% compound growth?",
        ),
        ("direct", "Calculate the percentage change from 100 to 125."),
    ]
    results = []
    for label, query in queries:
        response = workspace.api_client.do(
            "POST",
            f"/serving-endpoints/{config.serving_endpoint_name}/invocations",
            body={"messages": [{"role": "user", "content": query}]},
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )
        record = {"label": label, "query": query, "response": response}
        results.append(record)
        print(f"{label} endpoint response: {record['response']}")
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
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    workspace = WorkspaceClient(
        config=Config(
            profile=os.environ.get("DATABRICKS_CONFIG_PROFILE", "DEFAULT"),
            retry_timeout_seconds=CONTROL_PLANE_RETRY_TIMEOUT_SECONDS,
            http_timeout_seconds=CONTROL_PLANE_HTTP_TIMEOUT_SECONDS,
        )
    )
    config = load_config(workspace)
    preflight(config, workspace)
    if args.dry_run and not any(
        (args.log_register, args.deploy, args.test, args.all)
    ):
        return

    model_version = args.model_version
    if args.all or args.log_register:
        _, model_version, _ = log_and_register(config)
    if args.all or args.deploy:
        if not model_version:
            raise ValueError("--model-version is required for deploy-only execution")
        deploy(config, model_version, workspace)
    if args.all or args.test:
        test_endpoint(config, workspace)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Deployment operation failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
