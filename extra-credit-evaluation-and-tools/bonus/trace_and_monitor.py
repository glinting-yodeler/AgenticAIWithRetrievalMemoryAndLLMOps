"""Trace the multi-agent graph and inspect production inference-table telemetry.

Importing this module performs no authentication, graph construction, endpoint
request, or cloud mutation. Enabling inference tables requires the explicit
``--enable-inference-table`` CLI flag.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
GRAPH_PATH = ROOT / "ExtraCreditAssignment-1" / "agent" / "graph_multi.py"
RESULTS_DIR = ROOT / "ExtraCreditAssignment-1" / "bonus" / "results"
DEFAULT_TRACE_QUERY = "Rank Meridian's FY2023 segments by revenue."
DEFAULT_TRAFFIC = (
    ("genie", "Rank Meridian's FY2023 segments by revenue."),
    ("rag", "What risks did Meridian cite for its Automobile segment?"),
    ("uc_tools", "Calculate the percentage change from 100 to 125."),
    ("unsupported", "What was Meridian's employee satisfaction score in FY2023?"),
    (
        "combined",
        "Take Meridian's highest-revenue FY2023 segment and project its "
        "revenue after 3 years of 8% compound growth.",
    ),
)


@dataclass(frozen=True)
class MonitorConfig:
    """Non-secret configuration for tracing and production telemetry."""

    profile: str
    catalog: str
    schema: str
    endpoint: str
    llm_endpoint: str
    vector_endpoint: str
    vector_index: str
    genie_space_id: str
    experiment_name: str
    table_prefix: str
    warehouse_id: str

    @property
    def runtime_environment(self) -> dict[str, str]:
        return {
            "DATABRICKS_CONFIG_PROFILE": self.profile,
            "EC_LLM_ENDPOINT": self.llm_endpoint,
            "EC_VECTOR_SEARCH_ENDPOINT": self.vector_endpoint,
            "EC_VECTOR_SEARCH_INDEX": self.vector_index,
            "EC_GENIE_SPACE_ID": self.genie_space_id,
        }


def _value(explicit: str | None, env_name: str, default: str = "") -> str:
    return (explicit or os.getenv(env_name, "") or default).strip()


def load_config(args: argparse.Namespace, workspace: Any | None = None) -> MonitorConfig:
    """Resolve configuration and derive the user's trace experiment lazily."""

    profile = _value(args.profile, "DATABRICKS_CONFIG_PROFILE", "DEFAULT")
    catalog = _value(args.catalog, "EC_CATALOG", "cs4603")
    schema = _value(args.schema, "EC_SCHEMA", "default")
    endpoint = _value(
        args.endpoint,
        "EC_MULTI_SERVING_ENDPOINT_NAME",
        "ibrahim-document-analyst-multi",
    )
    values = {
        "llm_endpoint": _value(args.llm_endpoint, "EC_LLM_ENDPOINT"),
        "vector_endpoint": _value(args.vector_endpoint, "EC_VECTOR_SEARCH_ENDPOINT"),
        "vector_index": _value(args.vector_index, "EC_VECTOR_SEARCH_INDEX"),
        "genie_space_id": _value(args.genie_space_id, "EC_GENIE_SPACE_ID"),
    }
    missing = [name for name, value in values.items() if not value]
    needs_local = args.trace_local or args.all
    if needs_local and missing:
        raise OSError("Missing required configuration: " + ", ".join(missing))

    experiment = _value(args.experiment_name, "EC_MONITOR_EXPERIMENT_NAME")
    if not experiment:
        if workspace is None:
            from databricks.sdk import WorkspaceClient

            workspace = WorkspaceClient(profile=profile)
        user_name = workspace.current_user.me().user_name
        experiment = f"/Users/{user_name}/pa4-extra-credit-observability"
    return MonitorConfig(
        profile=profile,
        catalog=catalog,
        schema=schema,
        endpoint=endpoint,
        llm_endpoint=values["llm_endpoint"],
        vector_endpoint=values["vector_endpoint"],
        vector_index=values["vector_index"],
        genie_space_id=values["genie_space_id"],
        experiment_name=experiment,
        table_prefix=_value(
            args.table_prefix,
            "EC_INFERENCE_TABLE_PREFIX",
            "ibrahim_document_analyst_multi",
        ),
        warehouse_id=_value(args.warehouse_id, "EC_SQL_WAREHOUSE_ID"),
    )


def _load_graph_module() -> Any:
    spec = importlib.util.spec_from_file_location("part4_trace_graph", GRAPH_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load multi-agent graph: {GRAPH_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _span_duration_ms(span: Any) -> float | None:
    start = getattr(span, "start_time_ns", None)
    end = getattr(span, "end_time_ns", None)
    if isinstance(start, int) and isinstance(end, int) and end >= start:
        return (end - start) / 1_000_000
    return None


def _token_usage(span: Any) -> dict[str, Any] | None:
    attributes = getattr(span, "attributes", {}) or {}
    for key in (
        "mlflow.chat.tokenUsage",
        "mlflow.chat.token_usage",
        "token_usage",
        "usage",
    ):
        value = attributes.get(key)
        if value:
            return _json_safe(value)
    return None


def summarize_trace(trace: Any, *, run_id: str, experiment_name: str) -> dict[str, Any]:
    """Extract real span names, routes, timings, token usage, and errors."""

    spans = list(getattr(getattr(trace, "data", None), "spans", []) or [])
    routes: list[str] = []
    span_rows = []
    for span in spans:
        outputs = getattr(span, "outputs", None)
        if getattr(span, "name", "") == "supervisor" and isinstance(outputs, dict):
            route = str(outputs.get("next_agent", ""))
            if route and route != "synthesizer" and (not routes or routes[-1] != route):
                routes.append(route)
        status = getattr(span, "status", None)
        status_text = str(
            getattr(status, "status_code", None)
            or getattr(status, "value", None)
            or status
            or ""
        )
        span_rows.append(
            {
                "name": str(getattr(span, "name", "")),
                "span_type": str(getattr(span, "span_type", "")),
                "duration_ms": _span_duration_ms(span),
                "status": status_text,
                "token_usage": _token_usage(span),
            }
        )
    info = getattr(trace, "info", None)
    return {
        "experiment_name": experiment_name,
        "run_id": run_id,
        "trace_id": str(getattr(info, "trace_id", "") or ""),
        "trace_state": str(getattr(info, "state", "") or ""),
        "total_latency_ms": getattr(info, "execution_duration", None),
        "winning_nodes": routes,
        "span_count": len(span_rows),
        "spans": span_rows,
    }


def trace_local(config: MonitorConfig, question: str = DEFAULT_TRACE_QUERY) -> dict[str, Any]:
    """Run one live local graph invocation and return its persisted MLflow trace."""

    import mlflow
    from langchain_core.messages import HumanMessage

    os.environ.update(config.runtime_environment)
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    experiment = mlflow.set_experiment(config.experiment_name)
    mlflow.langchain.autolog(log_traces=True)
    graph = _load_graph_module().build_multi_graph()

    @mlflow.trace(name="part4_routed_query", span_type="CHAIN")
    def invoke() -> dict[str, Any]:
        return graph.invoke(
            {"messages": [HumanMessage(content=question)]},
            config={"recursion_limit": 40},
        )

    with mlflow.start_run(run_name="part4-trace-local") as run:
        result = invoke()
        run_id = run.info.run_id
        trace_id = mlflow.get_last_active_trace_id()
        mlflow.log_params({"query": question, "expected_route": "genie"})
    if not trace_id:
        raise RuntimeError("MLflow did not return a trace ID")
    mlflow.flush_trace_async_logging()
    trace = mlflow.get_trace(trace_id)
    if trace is None:
        raise RuntimeError(f"Trace could not be loaded: {trace_id}")
    summary = summarize_trace(
        trace,
        run_id=run_id,
        experiment_name=config.experiment_name,
    )
    summary.update(
        {
            "experiment_id": str(experiment.experiment_id),
            "question": question,
            "response": str(result.get("final_answer") or ""),
        }
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "trace_local.json"
    path.write_text(
        json.dumps(_json_safe(summary), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def invoke_endpoint(workspace: Any, endpoint: str, question: str) -> dict[str, Any]:
    """Invoke the existing endpoint once without hiding request errors."""

    started = time.perf_counter()
    response = workspace.api_client.do(
        "POST",
        f"/serving-endpoints/{endpoint}/invocations",
        body={"messages": [{"role": "user", "content": question}]},
        headers={"Accept": "application/json", "Content-Type": "application/json"},
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    request_id = ""
    if isinstance(response, dict):
        request_id = str(
            response.get("databricks_request_id")
            or response.get("request_id")
            or ""
        )
    return {
        "question": question,
        "latency_ms": elapsed_ms,
        "request_id": request_id,
        "response": _json_safe(response),
    }


def endpoint_status(workspace: Any, config: MonitorConfig) -> dict[str, Any]:
    """Return non-sensitive endpoint, tracing, and inference-table state."""

    endpoint = workspace.serving_endpoints.get(config.endpoint).as_dict()
    served = (endpoint.get("config") or {}).get("served_entities") or []
    environments = [entity.get("environment_vars") or {} for entity in served]
    return {
        "endpoint": config.endpoint,
        "state": endpoint.get("state"),
        "traffic_config": (endpoint.get("config") or {}).get("traffic_config"),
        "mlflow_tracing_enabled": any(
            values.get("ENABLE_MLFLOW_TRACING", "").lower() == "true"
            for values in environments
        ),
        "mlflow_experiment_ids": sorted(
            {
                values["MLFLOW_EXPERIMENT_ID"]
                for values in environments
                if values.get("MLFLOW_EXPERIMENT_ID")
            }
        ),
        "ai_gateway": endpoint.get("ai_gateway"),
        "expected_inference_table": (
            f"{config.catalog}.{config.schema}.{config.table_prefix}_payload"
        ),
    }


def enable_inference_table(workspace: Any, config: MonitorConfig) -> dict[str, Any]:
    """Enable payload logging once on the existing endpoint."""

    from databricks.sdk.service.serving import AiGatewayInferenceTableConfig

    response = workspace.serving_endpoints.put_ai_gateway(
        config.endpoint,
        inference_table_config=AiGatewayInferenceTableConfig(
            enabled=True,
            catalog_name=config.catalog,
            schema_name=config.schema,
            table_name_prefix=config.table_prefix,
        ),
    )
    return _json_safe(response.as_dict())


def generate_traffic(workspace: Any, config: MonitorConfig) -> list[dict[str, Any]]:
    """Send exactly five controlled requests covering all assignment routes."""

    return [
        {"route": route, **invoke_endpoint(workspace, config.endpoint, question)}
        for route, question in DEFAULT_TRAFFIC
    ]


def discover_inference_table(workspace: Any, config: MonitorConfig) -> Any | None:
    """Find the actual payload table by its configured prefix."""

    expected = f"{config.table_prefix}_payload".lower()
    candidates = list(workspace.tables.list(config.catalog, config.schema))
    return next(
        (
            table
            for table in candidates
            if str(getattr(table, "name", "")).lower() == expected
        ),
        None,
    )


def build_monitoring_sql(table_name: str, columns: set[str]) -> str:
    """Build aggregate SQL only from columns discovered in the live table."""

    if not re.fullmatch(r"[A-Za-z_][\w]*\.[A-Za-z_][\w]*\.[A-Za-z_][\w]*", table_name):
        raise ValueError("table_name must be a three-level identifier")
    time_column = next(
        (name for name in ("request_time", "timestamp_ms", "date") if name in columns),
        None,
    )
    latency_column = next(
        (
            name
            for name in ("execution_time_ms", "latency_ms", "execution_duration_ms")
            if name in columns
        ),
        None,
    )
    status_column = next(
        (name for name in ("status_code", "status", "error_code") if name in columns),
        None,
    )
    if time_column is None:
        raise ValueError("Inference table has no supported request-time column")
    latency_expression = (
        f"AVG({latency_column}) AS average_latency_ms"
        if latency_column
        else "CAST(NULL AS DOUBLE) AS average_latency_ms"
    )
    error_expression = (
        f"SUM(CASE WHEN {status_column} IS NOT NULL "
        f"AND CAST({status_column} AS STRING) NOT IN ('200', 'OK', 'SUCCESS') "
        "THEN 1 ELSE 0 END) AS error_count"
        if status_column
        else "CAST(NULL AS BIGINT) AS error_count"
    )
    return (
        "SELECT\n"
        f"  date_trunc('minute', {time_column}) AS minute,\n"
        "  COUNT(*) AS request_count,\n"
        f"  {latency_expression},\n"
        f"  {error_expression}\n"
        f"FROM {table_name}\n"
        "GROUP BY 1\n"
        "ORDER BY 1"
    )


def _warehouse_id(workspace: Any, configured: str) -> str:
    if configured:
        return configured
    for warehouse in workspace.warehouses.list():
        state = str(getattr(getattr(warehouse, "state", None), "value", None) or "")
        if state in {"RUNNING", "STARTING"} and warehouse.id:
            return warehouse.id
    raise RuntimeError("No running or starting SQL warehouse is available")


def _statement_rows(response: Any) -> list[dict[str, Any]]:
    columns = (
        getattr(getattr(response, "manifest", None), "schema", None)
        and getattr(response.manifest.schema, "columns", None)
    ) or []
    names = [str(getattr(column, "name", "")) for column in columns]
    data = getattr(getattr(response, "result", None), "data_array", None) or []
    return [dict(zip(names, row, strict=False)) for row in data]


def query_inference_table(workspace: Any, config: MonitorConfig) -> dict[str, Any]:
    """Query live inference traffic or report that the table has not appeared."""

    table = discover_inference_table(workspace, config)
    if table is None:
        return {
            "available": False,
            "expected_table": (
                f"{config.catalog}.{config.schema}.{config.table_prefix}_payload"
            ),
            "reason": "Inference table has not appeared in Unity Catalog yet.",
        }
    full_name = f"{config.catalog}.{config.schema}.{table.name}"
    detail = workspace.tables.get(full_name)
    columns = {
        str(column.name)
        for column in (getattr(detail, "columns", None) or [])
        if getattr(column, "name", None)
    }
    sql = build_monitoring_sql(full_name, columns)
    response = workspace.statement_execution.execute_statement(
        statement=sql,
        warehouse_id=_warehouse_id(workspace, config.warehouse_id),
        catalog=config.catalog,
        schema=config.schema,
        wait_timeout="50s",
    )
    state = str(
        getattr(getattr(getattr(response, "status", None), "state", None), "value", "")
    )
    if state not in {"SUCCEEDED", ""}:
        raise RuntimeError(
            f"Monitoring SQL did not succeed: {state}: "
            f"{getattr(getattr(response, 'status', None), 'error', None)}"
        )
    return {
        "available": True,
        "table": full_name,
        "columns": sorted(columns),
        "sql": sql,
        "rows": _statement_rows(response),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--trace-local", action="store_true")
    action.add_argument("--trace-endpoint", action="store_true")
    action.add_argument("--check-inference-table", action="store_true")
    action.add_argument("--enable-inference-table", action="store_true")
    action.add_argument("--generate-traffic", action="store_true")
    action.add_argument("--query-inference-table", action="store_true")
    action.add_argument("--all", action="store_true")
    parser.add_argument("--question", default=DEFAULT_TRACE_QUERY)
    parser.add_argument("--profile")
    parser.add_argument("--catalog")
    parser.add_argument("--schema")
    parser.add_argument("--endpoint")
    parser.add_argument("--llm-endpoint")
    parser.add_argument("--vector-endpoint")
    parser.add_argument("--vector-index")
    parser.add_argument("--genie-space-id")
    parser.add_argument("--experiment-name")
    parser.add_argument("--table-prefix")
    parser.add_argument("--warehouse-id")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        from databricks.sdk import WorkspaceClient

        workspace = WorkspaceClient(
            profile=_value(args.profile, "DATABRICKS_CONFIG_PROFILE", "DEFAULT")
        )
        config = load_config(args, workspace)
        output: dict[str, Any] = {"config": asdict(config)}
        output["config"].pop("warehouse_id", None)
        if args.trace_local or args.all:
            output["local_trace"] = trace_local(config, args.question)
        if args.trace_endpoint or args.all:
            output["endpoint_trace"] = invoke_endpoint(
                workspace, config.endpoint, args.question
            )
        if args.check_inference_table or args.all:
            output["inference_state"] = endpoint_status(workspace, config)
        if args.enable_inference_table:
            output["enable_result"] = enable_inference_table(workspace, config)
        if args.generate_traffic:
            output["traffic"] = generate_traffic(workspace, config)
        if args.query_inference_table or args.all:
            output["inference_query"] = query_inference_table(workspace, config)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        action_name = next(
            name.replace("-", "_")
            for name in (
                "trace-local",
                "trace-endpoint",
                "check-inference-table",
                "enable-inference-table",
                "generate-traffic",
                "query-inference-table",
                "all",
            )
            if getattr(args, name.replace("-", "_"))
        )
        (RESULTS_DIR / f"monitor_{action_name}.json").write_text(
            json.dumps(_json_safe(output), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(_json_safe(output), indent=2, ensure_ascii=False))
    except Exception as exc:
        if "config" in locals():
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            failure = {
                "operation": next(
                    (
                        name
                        for name in (
                            "trace_local",
                            "trace_endpoint",
                            "check_inference_table",
                            "enable_inference_table",
                            "generate_traffic",
                            "query_inference_table",
                            "all",
                        )
                        if getattr(args, name)
                    ),
                    "unknown",
                ),
                "endpoint": config.endpoint,
                "error": str(exc),
            }
            (RESULTS_DIR / "monitor_last_failure.json").write_text(
                json.dumps(failure, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        print(f"Tracing and monitoring operation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
