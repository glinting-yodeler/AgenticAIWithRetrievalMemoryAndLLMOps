"""Validate, run, export, and compare Part 3 agent evaluations.

Importing this module performs no authentication, graph construction, prediction,
judge call, MLflow run creation, or filesystem mutation. Cloud work is available
only through the explicit ``--baseline`` and ``--post-fix`` CLI modes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from mlflow.genai.scorers import (
    Correctness,
    RelevanceToQuery,
    scorer,
)

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = EVAL_DIR / "eval_dataset.jsonl"
DEFAULT_RESULTS_DIR = EVAL_DIR / "results"
GRAPH_MULTI_PATH = ROOT / "ExtraCreditAssignment-1" / "agent" / "graph_multi.py"
REQUIRED_FIELDS = {
    "request",
    "expected_response",
    "expected_facts",
    "expected_route",
    "category",
    "source_type",
    "notes",
}
REQUIRED_CATEGORIES = {
    "retrieval",
    "calculation",
    "structured",
    "multi_hop",
    "unsupported",
}
REQUIRED_ROUTE_COMPONENTS = {"rag", "genie", "uc_tools"}
JUDGE_NAMES = (
    "correctness",
    "groundedness",
    "relevance",
    "context_relevance",
)
JUDGE_MODEL = "databricks"
JUDGE_CONFIG = {
    "correctness": "MLflow Correctness against expected_facts",
    "groundedness": "MLflow is_grounded over traced specialist evidence",
    "relevance": "MLflow RelevanceToQuery",
    "context_relevance": "MLflow is_context_relevant over traced specialist evidence",
    "judge_model": JUDGE_MODEL,
}


def load_dataset(path: Path | str = DEFAULT_DATASET) -> list[dict[str, Any]]:
    """Load a UTF-8 JSONL dataset and identify malformed lines precisely."""

    dataset_path = Path(path)
    records: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {dataset_path}: {exc.msg}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"Line {line_number} of {dataset_path} must contain a JSON object"
                )
            records.append(record)
    return records


def dataset_sha256(path: Path | str = DEFAULT_DATASET) -> str:
    """Return the exact dataset byte hash used to lock baseline/post-fix inputs."""

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def judge_config_sha256() -> str:
    """Return a stable hash of the judge names, mappings, and model."""

    payload = json.dumps(JUDGE_CONFIG, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _non_empty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_dataset(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Validate minimum size, schema, coverage, uniqueness, and route diversity."""

    if len(records) < 10:
        raise ValueError(f"Evaluation dataset requires at least 10 examples; found {len(records)}")

    requests: list[str] = []
    categories: Counter[str] = Counter()
    routes: Counter[str] = Counter()
    unsupported_count = 0
    combined_count = 0
    for index, record in enumerate(records, start=1):
        missing = sorted(REQUIRED_FIELDS - record.keys())
        if missing:
            raise ValueError(f"Example {index} is missing fields: {', '.join(missing)}")
        if not _non_empty_text(record["request"]):
            raise ValueError(f"Example {index} has an empty request")
        if not _non_empty_text(record["expected_response"]):
            raise ValueError(f"Example {index} has an empty expected_response")
        facts = record["expected_facts"]
        if (
            not isinstance(facts, list)
            or not facts
            or any(not _non_empty_text(fact) for fact in facts)
        ):
            raise ValueError(f"Example {index} requires non-empty expected_facts")
        for field in ("expected_route", "category", "source_type", "notes"):
            if not _non_empty_text(record[field]):
                raise ValueError(f"Example {index} has an empty {field}")

        request = record["request"].strip()
        category = record["category"].strip()
        route = record["expected_route"].strip()
        requests.append(request)
        categories[category] += 1
        routes[route] += 1
        if category == "unsupported" or record.get("should_refuse") is True:
            unsupported_count += 1
        if "+" in route:
            combined_count += 1

    duplicates = sorted(request for request, count in Counter(requests).items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate evaluation requests: {duplicates}")
    missing_categories = sorted(REQUIRED_CATEGORIES - categories.keys())
    if missing_categories:
        raise ValueError(f"Missing required categories: {', '.join(missing_categories)}")
    route_components = {
        component
        for route in routes
        for component in route.split("+")
    }
    missing_routes = sorted(REQUIRED_ROUTE_COMPONENTS - route_components)
    if missing_routes:
        raise ValueError(f"Missing required route coverage: {', '.join(missing_routes)}")
    if unsupported_count < 1:
        raise ValueError("At least one unsupported/unanswerable example is required")
    if combined_count < 1:
        raise ValueError("At least one combined-path example is required")

    return {
        "example_count": len(records),
        "category_counts": dict(sorted(categories.items())),
        "route_counts": dict(sorted(routes.items())),
        "unsupported_count": unsupported_count,
        "combined_path_count": combined_count,
        "unique_requests": True,
    }


def evaluation_rows(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map the student JSONL schema to MLflow 3 GenAI evaluation columns."""

    rows = []
    for record in records:
        expectations = {
            "expected_facts": record["expected_facts"],
            "expected_route": record["expected_route"],
            "expected_citation": record.get("expected_citation", ""),
            "should_refuse": bool(record.get("should_refuse", False)),
        }
        numeric_tolerance = record.get("numeric_tolerance")
        if numeric_tolerance is not None:
            expectations["numeric_tolerance"] = numeric_tolerance
        rows.append(
            {
                "inputs": {"request": record["request"]},
                "expectations": expectations,
                "tags": {
                    "category": record["category"],
                    "source_type": record["source_type"],
                    "notes": record["notes"],
                },
            }
        )
    return rows


def _span_output(span: Any) -> dict[str, Any]:
    value = getattr(span, "outputs", None)
    return value if isinstance(value, dict) else {}


def actual_routes(trace: Any) -> list[str]:
    """Extract ordered specialist decisions from real supervisor trace spans."""

    normalized = {
        "rag_agent": "rag",
        "genie": "genie",
        "mcp_tools": "uc_tools",
    }
    routes: list[str] = []
    spans = getattr(getattr(trace, "data", None), "spans", []) or []
    for span in spans:
        if getattr(span, "name", "") != "supervisor":
            continue
        route = normalized.get(str(_span_output(span).get("next_agent", "")))
        if route and (not routes or routes[-1] != route):
            routes.append(route)
    return routes


def actual_route(trace: Any) -> str:
    """Return an ordered ``+`` route label for comparison with expectations."""

    return "+".join(actual_routes(trace))


def _output_text(outputs: Any) -> str:
    if isinstance(outputs, str):
        return outputs
    if isinstance(outputs, dict):
        for key in ("response", "output", "content", "answer"):
            if isinstance(outputs.get(key), str):
                return outputs[key]
    return json.dumps(outputs, ensure_ascii=False, default=str)


def evidence_context(trace: Any) -> list[Any]:
    """Extract actual RAG, Genie, and UC evidence from specialist trace spans."""

    evidence: list[Any] = []
    spans = getattr(getattr(trace, "data", None), "spans", []) or []
    for span in spans:
        name = getattr(span, "name", "")
        span_type = str(getattr(getattr(span, "span_type", None), "value", None) or getattr(span, "span_type", ""))
        outputs = getattr(span, "outputs", None)
        if name == "VectorStoreRetriever" or span_type == "RETRIEVER":
            if outputs:
                evidence.append({"source": "rag_retriever", "content": outputs})
        elif name in {"genie", "mcp_tools"} and isinstance(outputs, dict):
            step_results = outputs.get("step_results")
            if step_results:
                evidence.append({"source": name, "content": step_results[-1]})
    if not evidence:
        evidence.append(
            {
                "source": "trace",
                "content": "No successful specialist evidence was recorded.",
            }
        )
    return evidence


@scorer(name="groundedness", aggregations=["mean"])
def groundedness(inputs: dict[str, Any], outputs: Any, trace: Any) -> Any:
    """Use MLflow's official groundedness judge over all routed evidence types."""

    from mlflow.genai.judges import is_grounded

    return is_grounded(
        request=str(inputs.get("request", "")),
        response=_output_text(outputs),
        context=evidence_context(trace),
        name="groundedness",
        model=JUDGE_MODEL,
    )


@scorer(name="context_relevance", aggregations=["mean"])
def context_relevance(inputs: dict[str, Any], trace: Any) -> Any:
    """Use MLflow's official context judge over traced specialist evidence."""

    from mlflow.genai.judges import is_context_relevant

    return is_context_relevant(
        request=str(inputs.get("request", "")),
        context=evidence_context(trace),
        name="context_relevance",
        model=JUDGE_MODEL,
    )


@scorer(name="route_correctness", aggregations=["mean"], pass_if=lambda value: value >= 1)
def route_correctness(expectations: dict[str, Any], trace: Any) -> int:
    """Score exact ordered RAG/Genie/UC route agreement."""

    return int(actual_route(trace) == expectations.get("expected_route", ""))


@scorer(name="citation_presence", aggregations=["mean"], pass_if=lambda value: value >= 1)
def citation_presence(outputs: Any, expectations: dict[str, Any]) -> int:
    """Require the expected report or governed-table provenance when specified."""

    citation = str(expectations.get("expected_citation", "") or "").strip().lower()
    if not citation:
        return 1
    return int(citation in _output_text(outputs).lower())


@scorer(name="refusal_correctness", aggregations=["mean"], pass_if=lambda value: value >= 1)
def refusal_correctness(outputs: Any, expectations: dict[str, Any]) -> int:
    """Require an explicit grounded refusal only for unsupported examples."""

    if not expectations.get("should_refuse"):
        return 1
    response = _output_text(outputs).lower()
    refusal_terms = (
        "not provide",
        "not available",
        "not found",
        "do not provide",
        "does not provide",
        "unavailable",
        "cannot determine",
        "unable to determine",
    )
    return int(any(term in response for term in refusal_terms))


def build_scorers() -> list[Any]:
    """Construct the unchanged official and deterministic judge configuration."""

    return [
        Correctness(name="correctness", model=JUDGE_MODEL),
        groundedness,
        RelevanceToQuery(name="relevance", model=JUDGE_MODEL),
        context_relevance,
        route_correctness,
        citation_presence,
        refusal_correctness,
    ]


def _required_runtime_value(
    explicit: str | None,
    primary_env: str,
    fallback_env: str | None = None,
) -> str:
    value = (explicit or os.getenv(primary_env, "")).strip()
    if not value and fallback_env:
        value = os.getenv(fallback_env, "").strip()
    if not value:
        names = primary_env if not fallback_env else f"{primary_env} or {fallback_env}"
        raise OSError(f"Missing required configuration: {names}")
    return value


def configure_local_runtime(args: argparse.Namespace) -> dict[str, str]:
    """Resolve non-secret graph configuration without reading or printing credentials."""

    runtime = {
        "DATABRICKS_CONFIG_PROFILE": args.profile,
        "EC_LLM_ENDPOINT": _required_runtime_value(
            args.llm_endpoint, "EC_LLM_ENDPOINT", "DATABRICKS_MODEL"
        ),
        "EC_VECTOR_SEARCH_ENDPOINT": _required_runtime_value(
            args.vector_endpoint,
            "EC_VECTOR_SEARCH_ENDPOINT",
            "VECTOR_SEARCH_ENDPOINT",
        ),
        "EC_VECTOR_SEARCH_INDEX": _required_runtime_value(
            args.vector_index,
            "EC_VECTOR_SEARCH_INDEX",
            "VECTOR_SEARCH_INDEX",
        ),
        "EC_GENIE_SPACE_ID": _required_runtime_value(
            args.genie_space_id,
            "EC_GENIE_SPACE_ID",
        ),
    }
    if args.prompt_uri:
        runtime["EC_MULTI_SYNTHESIZER_PROMPT_URI"] = args.prompt_uri.strip()
    else:
        os.environ.pop("EC_MULTI_SYNTHESIZER_PROMPT_URI", None)
    os.environ.update(runtime)
    return runtime


def _load_graph_module() -> Any:
    spec = importlib.util.spec_from_file_location("part3_graph_multi", GRAPH_MULTI_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load multi-agent graph: {GRAPH_MULTI_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_local_predict_fn(args: argparse.Namespace) -> Callable[[str], str]:
    """Build one live local graph predictor whose nested operations are traced."""

    import mlflow
    from langchain_core.messages import HumanMessage

    configure_local_runtime(args)
    graph = _load_graph_module().build_multi_graph()

    @mlflow.trace(name="part3_multi_agent_prediction")
    def predict(request: str) -> str:
        try:
            result = graph.invoke(
                {"messages": [HumanMessage(content=request)]},
                config={"recursion_limit": 40},
            )
            answer = result.get("final_answer", "")
            if not answer:
                returned = result.get("messages", [])
                if returned:
                    answer = getattr(returned[-1], "content", "")
            return str(answer or "The Meridian multi-agent analyst returned no answer.")
        except Exception as exc:
            return f"evaluation prediction error: {type(exc).__name__}: {exc}"

    return predict


def _endpoint_response_text(response: Any) -> str:
    if not isinstance(response, dict):
        return str(response)
    messages = response.get("messages") or []
    if messages:
        content = messages[-1].get("content") if isinstance(messages[-1], dict) else None
        if content:
            return str(content)
    return json.dumps(response, ensure_ascii=False, default=str)


def build_endpoint_predict_fn(args: argparse.Namespace) -> Callable[[str], str]:
    """Build a traced served-endpoint wrapper for optional output-only evaluation."""

    import mlflow
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.serving import EndpointStateReady

    endpoint_name = (args.endpoint or "").strip()
    if not endpoint_name:
        raise OSError("--endpoint is required when --target endpoint is selected")
    workspace = WorkspaceClient(profile=args.profile)
    endpoint = workspace.serving_endpoints.get(endpoint_name)
    if getattr(getattr(endpoint, "state", None), "ready", None) != EndpointStateReady.READY:
        raise RuntimeError(f"Endpoint is not READY: {endpoint_name}")

    @mlflow.trace(name="part3_endpoint_prediction")
    def predict(request: str) -> str:
        try:
            response = workspace.api_client.do(
                "POST",
                f"/serving-endpoints/{endpoint_name}/invocations",
                body={"messages": [{"role": "user", "content": request}]},
                headers={"Accept": "application/json", "Content-Type": "application/json"},
            )
            return _endpoint_response_text(response)
        except Exception as exc:
            return f"evaluation prediction error: {type(exc).__name__}: {exc}"

    return predict


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    return str(value)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(_json_safe(record), ensure_ascii=False) + "\n")


def _cell_value(row: Any, name: str) -> Any:
    try:
        return row.get(name)
    except Exception:
        return None


def _trace_id(trace: Any) -> str:
    info = getattr(trace, "info", None)
    return str(
        getattr(info, "trace_id", None)
        or getattr(info, "request_id", None)
        or ""
    )


def _trace_latency_ms(trace: Any) -> int | None:
    value = getattr(getattr(trace, "info", None), "execution_duration", None)
    return int(value) if isinstance(value, (int, float)) else None


def _score_value(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return None if math.isnan(float(value)) else float(value)
    normalized = str(getattr(value, "value", value)).strip().lower()
    if normalized in {"yes", "true", "pass", "passed"}:
        return 1.0
    if normalized in {"no", "false", "fail", "failed"}:
        return 0.0
    try:
        parsed = float(normalized)
    except ValueError:
        return None
    return None if math.isnan(parsed) else parsed


def _score_column(frame: Any, scorer_name: str) -> str | None:
    target = f"{scorer_name}/value"
    if target in frame.columns:
        return target
    matches = [
        column
        for column in frame.columns
        if column.endswith("/value") and scorer_name in column.lower()
    ]
    return matches[0] if matches else None


def canonical_metrics(raw_metrics: dict[str, Any]) -> dict[str, float | None]:
    """Map installed MLflow aggregate names to assignment metric names."""

    mapped: dict[str, float | None] = {}
    for name in (*JUDGE_NAMES, "route_correctness", "citation_presence", "refusal_correctness"):
        candidates = [
            key
            for key in raw_metrics
            if key == name
            or key.startswith(f"{name}/")
            or key.startswith(f"{name}_")
        ]
        selected = next(
            (key for key in candidates if key.endswith("/mean")),
            candidates[0] if candidates else None,
        )
        mapped[name] = _score_value(raw_metrics.get(selected)) if selected else None
    return mapped


def flatten_results(
    result_frame: Any,
    records: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create a stable grader-facing per-example table from MLflow result rows."""

    by_request = {record["request"]: record for record in records}
    flattened: list[dict[str, Any]] = []
    for _, row in result_frame.iterrows():
        inputs = _cell_value(row, "inputs") or _cell_value(row, "request") or {}
        request = inputs.get("request", "") if isinstance(inputs, dict) else str(inputs)
        source = by_request.get(request, {})
        outputs = _cell_value(row, "outputs")
        if outputs is None:
            outputs = _cell_value(row, "response")
        trace = _cell_value(row, "trace")
        if isinstance(trace, str):
            try:
                from mlflow.entities import Trace

                trace = Trace.from_json(trace)
            except Exception:
                trace = None
        record: dict[str, Any] = {
            "request": request,
            "category": source.get("category", ""),
            "expected_route": source.get("expected_route", ""),
            "actual_route": actual_route(trace) if trace is not None else "",
            "response": _output_text(outputs),
            "trace_id": _trace_id(trace),
            "latency_ms": _trace_latency_ms(trace),
        }
        score_values: list[float] = []
        failure_details: list[str] = []
        for scorer_name in (
            *JUDGE_NAMES,
            "route_correctness",
            "citation_presence",
            "refusal_correctness",
        ):
            column = _score_column(result_frame, scorer_name)
            raw_value = _cell_value(row, column) if column else None
            numeric_value = _score_value(raw_value)
            record[scorer_name] = numeric_value
            if scorer_name in JUDGE_NAMES and numeric_value is not None:
                score_values.append(numeric_value)
            rationale = _cell_value(row, f"{scorer_name}/rationale")
            error = _cell_value(row, f"{scorer_name}/error_message")
            record[f"{scorer_name}_rationale"] = "" if rationale is None else str(rationale)
            record[f"{scorer_name}_error"] = "" if error is None else str(error)
            if error:
                failure_details.append(f"{scorer_name}: {error}")
            elif numeric_value is not None and numeric_value < 1:
                failure_details.append(
                    f"{scorer_name}: {record[f'{scorer_name}_rationale'] or raw_value}"
                )
        record["quality_score"] = (
            sum(score_values) / len(score_values) if score_values else None
        )
        record["passed"] = not failure_details
        record["failure_explanation"] = " | ".join(failure_details)
        flattened.append(record)
    return flattened


def _write_csv(path: Path, records: Sequence[dict[str, Any]]) -> None:
    if not records:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for record in records:
        for key in record:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _prepare_output_dir(base: Path, label: str) -> Path:
    target = base / label
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite preserved {label} results: {target}"
        )
    target.mkdir(parents=True, exist_ok=True)
    return target


def export_evaluation(
    output_dir: Path,
    *,
    label: str,
    dataset_path: Path,
    dataset_summary: dict[str, Any],
    experiment_name: str,
    target: str,
    endpoint: str,
    result: Any,
    records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Persist aggregate, per-example, response, feedback, and run metadata files."""

    raw_metrics = dict(result.metrics)
    metrics = {
        "canonical": canonical_metrics(raw_metrics),
        "raw": _json_safe(raw_metrics),
    }
    flattened = flatten_results(result.result_df, records)
    metadata = {
        "label": label,
        "run_id": result.run_id,
        "experiment_name": experiment_name,
        "target": target,
        "endpoint": endpoint if target == "endpoint" else "",
        "dataset_path": str(dataset_path.resolve()),
        "dataset_sha256": dataset_sha256(dataset_path),
        "judge_config": JUDGE_CONFIG,
        "judge_config_sha256": judge_config_sha256(),
        "dataset_summary": dataset_summary,
        "mlflow_version": __import__("mlflow").__version__,
    }
    _write_json(output_dir / "metrics.json", metrics)
    _write_json(output_dir / "run_metadata.json", metadata)
    _write_csv(output_dir / "per_example.csv", flattened)
    _write_jsonl(
        output_dir / "responses.jsonl",
        [
            {
                "request": row["request"],
                "response": row["response"],
                "expected_route": row["expected_route"],
                "actual_route": row["actual_route"],
                "trace_id": row["trace_id"],
                "latency_ms": row["latency_ms"],
                "passed": row["passed"],
                "failure_explanation": row["failure_explanation"],
            }
            for row in flattened
        ],
    )
    feedback_rows = []
    for row in flattened:
        feedback: dict[str, Any] = {"request": row["request"]}
        for judge in JUDGE_NAMES:
            feedback[judge] = row[judge]
            feedback[f"{judge}_rationale"] = row[f"{judge}_rationale"]
            feedback[f"{judge}_error"] = row[f"{judge}_error"]
        feedback_rows.append(feedback)
    _write_csv(output_dir / "judge_feedback.csv", feedback_rows)
    return {"metrics": metrics, "metadata": metadata, "per_example": flattened}


def run_evaluation(args: argparse.Namespace, label: str) -> dict[str, Any]:
    """Run one immutable full-dataset evaluation and export every required artifact."""

    import mlflow

    dataset_path = Path(args.dataset)
    records = load_dataset(dataset_path)
    summary = validate_dataset(records)
    output_dir = _prepare_output_dir(Path(args.output_dir), label)

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    from databricks.sdk import WorkspaceClient

    workspace = WorkspaceClient(profile=args.profile)
    experiment_name = (args.experiment_name or "").strip()
    if not experiment_name:
        experiment_name = (
            f"/Users/{workspace.current_user.me().user_name}/"
            "pa4-extra-credit-agent-evaluation"
        )
    experiment = mlflow.set_experiment(experiment_name)
    mlflow.langchain.autolog(log_traces=True)
    os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", str(args.max_workers))
    os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS", "4")
    predict_fn = (
        build_local_predict_fn(args)
        if args.target == "local"
        else build_endpoint_predict_fn(args)
    )
    print(
        f"Running {label} evaluation: {len(records)} examples, target={args.target}, "
        f"experiment={experiment_name}"
    )
    print(f"Dataset SHA-256: {dataset_sha256(dataset_path)}")
    with mlflow.start_run(run_name=f"part3-{label}") as run:
        mlflow.log_params(
            {
                "evaluation_label": label,
                "example_count": len(records),
                "dataset_sha256": dataset_sha256(dataset_path),
                "judge_config_sha256": judge_config_sha256(),
                "prediction_target": args.target,
            }
        )
        result = mlflow.genai.evaluate(
            data=evaluation_rows(records),
            predict_fn=predict_fn,
            scorers=build_scorers(),
        )
        if result.run_id != run.info.run_id:
            print(
                f"MLflow evaluation run {result.run_id} differs from active wrapper "
                f"run {run.info.run_id}; preserving the evaluation run ID."
            )
    required_metrics = canonical_metrics(dict(result.metrics))
    missing_judges = [name for name in JUDGE_NAMES if required_metrics[name] is None]
    if missing_judges:
        raise RuntimeError(
            "Required MLflow judge metrics are missing: " + ", ".join(missing_judges)
        )
    exported = export_evaluation(
        output_dir,
        label=label,
        dataset_path=dataset_path,
        dataset_summary=summary,
        experiment_name=experiment_name,
        target=args.target,
        endpoint=args.endpoint,
        result=result,
        records=records,
    )
    exported["metadata"]["experiment_id"] = str(experiment.experiment_id)
    if args.prompt_uri:
        exported["metadata"]["prompt_uri"] = args.prompt_uri
        exported["metadata"]["prompt_version"] = args.prompt_version
    _write_json(output_dir / "run_metadata.json", exported["metadata"])
    print(f"{label} run ID: {result.run_id}")
    print(f"{label} canonical metrics: {exported['metrics']['canonical']}")
    print(f"Saved {label} artifacts under {output_dir}")
    return exported


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _optional_float(value: Any) -> float | None:
    if value in (None, "", "None", "nan"):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(parsed) else parsed


def compare_evaluations(results_dir: Path | str = DEFAULT_RESULTS_DIR) -> dict[str, Any]:
    """Compare preserved baseline/post-fix outputs and expose every regression."""

    root = Path(results_dir)
    baseline_metadata = json.loads(
        (root / "baseline" / "run_metadata.json").read_text(encoding="utf-8")
    )
    post_metadata = json.loads(
        (root / "post_fix" / "run_metadata.json").read_text(encoding="utf-8")
    )
    if baseline_metadata["dataset_sha256"] != post_metadata["dataset_sha256"]:
        raise ValueError("Baseline and post-fix dataset hashes differ")
    if baseline_metadata["judge_config_sha256"] != post_metadata["judge_config_sha256"]:
        raise ValueError("Baseline and post-fix judge configuration hashes differ")

    baseline_metrics = json.loads(
        (root / "baseline" / "metrics.json").read_text(encoding="utf-8")
    )["canonical"]
    post_metrics = json.loads(
        (root / "post_fix" / "metrics.json").read_text(encoding="utf-8")
    )["canonical"]
    aggregate_rows = []
    for metric in (*JUDGE_NAMES, "route_correctness", "citation_presence", "refusal_correctness"):
        baseline = _optional_float(baseline_metrics.get(metric))
        post_fix = _optional_float(post_metrics.get(metric))
        delta = None if baseline is None or post_fix is None else post_fix - baseline
        relative = (
            None
            if delta is None or baseline in (None, 0)
            else delta / baseline
        )
        aggregate_rows.append(
            {
                "metric": metric,
                "baseline": baseline,
                "post_fix": post_fix,
                "absolute_delta": delta,
                "relative_change": relative,
            }
        )

    baseline_rows = {
        row["request"]: row
        for row in _read_csv(root / "baseline" / "per_example.csv")
    }
    post_rows = {
        row["request"]: row
        for row in _read_csv(root / "post_fix" / "per_example.csv")
    }
    if baseline_rows.keys() != post_rows.keys():
        raise ValueError("Baseline and post-fix per-example request sets differ")
    per_example_rows = []
    for request, baseline_row in baseline_rows.items():
        post_row = post_rows[request]
        baseline_score = _optional_float(baseline_row.get("quality_score"))
        post_score = _optional_float(post_row.get("quality_score"))
        delta = (
            None
            if baseline_score is None or post_score is None
            else post_score - baseline_score
        )
        if delta is None or math.isclose(delta, 0.0, abs_tol=1e-12):
            outcome = "unchanged"
        elif delta > 0:
            outcome = "improved"
        else:
            outcome = "regressed"
        per_example_rows.append(
            {
                "request": request,
                "category": baseline_row.get("category", ""),
                "baseline_score": baseline_score,
                "post_fix_score": post_score,
                "delta": delta,
                "baseline_route": baseline_row.get("actual_route", ""),
                "post_fix_route": post_row.get("actual_route", ""),
                "outcome": outcome,
                "baseline_failure": baseline_row.get("failure_explanation", ""),
                "post_fix_failure": post_row.get("failure_explanation", ""),
            }
        )

    comparison_dir = root / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(comparison_dir / "aggregate_delta.csv", aggregate_rows)
    _write_csv(comparison_dir / "per_example_delta.csv", per_example_rows)
    payload = {
        "dataset_sha256": baseline_metadata["dataset_sha256"],
        "judge_config_sha256": baseline_metadata["judge_config_sha256"],
        "baseline_run_id": baseline_metadata["run_id"],
        "post_fix_run_id": post_metadata["run_id"],
        "aggregate": aggregate_rows,
        "per_example": per_example_rows,
        "improved_count": sum(row["outcome"] == "improved" for row in per_example_rows),
        "unchanged_count": sum(row["outcome"] == "unchanged" for row in per_example_rows),
        "regressed_count": sum(row["outcome"] == "regressed" for row in per_example_rows),
    }
    _write_json(comparison_dir / "comparison.json", payload)
    print(f"Saved comparison artifacts under {comparison_dir}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--validate-dataset", action="store_true")
    action.add_argument("--baseline", action="store_true")
    action.add_argument("--post-fix", action="store_true")
    action.add_argument("--prompt-v1", action="store_true")
    action.add_argument("--prompt-v2", action="store_true")
    action.add_argument("--compare", action="store_true")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--target", choices=("local", "endpoint"), default="local")
    parser.add_argument("--endpoint", default="")
    parser.add_argument("--profile", default=os.getenv("DATABRICKS_CONFIG_PROFILE", "DEFAULT"))
    parser.add_argument("--experiment-name", default="")
    parser.add_argument("--llm-endpoint")
    parser.add_argument("--vector-endpoint")
    parser.add_argument("--vector-index")
    parser.add_argument("--genie-space-id")
    parser.add_argument("--prompt-uri", default="")
    parser.add_argument("--prompt-version", type=int)
    parser.add_argument("--max-workers", type=int, default=2)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.validate_dataset:
            records = load_dataset(args.dataset)
            summary = validate_dataset(records)
            summary["dataset_sha256"] = dataset_sha256(args.dataset)
            summary["judge_config_sha256"] = judge_config_sha256()
            print(json.dumps(summary, indent=2, ensure_ascii=False))
        elif args.baseline:
            run_evaluation(args, "baseline")
        elif args.post_fix:
            run_evaluation(args, "post_fix")
        elif args.prompt_v1:
            if not args.prompt_uri or not args.prompt_version:
                raise ValueError(
                    "--prompt-v1 requires --prompt-uri and --prompt-version"
                )
            run_evaluation(args, "prompt_v1")
        elif args.prompt_v2:
            if not args.prompt_uri or not args.prompt_version:
                raise ValueError(
                    "--prompt-v2 requires --prompt-uri and --prompt-version"
                )
            run_evaluation(args, "prompt_v2")
        elif args.compare:
            compare_evaluations(args.output_dir)
    except Exception as exc:
        print(f"Evaluation operation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
