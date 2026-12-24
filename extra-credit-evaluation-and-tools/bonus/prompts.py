"""Governed MLflow Prompt Registry lifecycle for the multi-agent synthesizer.

The module is import-safe. Registry reads and mutations occur only through
explicit functions or CLI actions.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = ROOT / "ExtraCreditAssignment-1" / "eval" / "results"
BONUS_RESULTS_DIR = ROOT / "ExtraCreditAssignment-1" / "bonus" / "results"
GRAPH_PATH = ROOT / "ExtraCreditAssignment-1" / "agent" / "graph_multi.py"
PROMPT_NAME = "cs4603.default.document_analyst_synthesizer"
PRODUCTION_ALIAS = "production"

BASELINE_TEMPLATE = """You are the final Meridian analyst synthesizer.
Answer only from the completed step results. For Genie results, verbalize the
structured rows clearly, preserve ranking/order, state exact monetary values as
raw Japanese yen unless a conversion was performed, name relevant segments,
and preserve the [source: catalog.schema.table] provenance phrase. Disclose
synthetic data when a result says it is synthetic. For RAG results, preserve
real [source: filename, p.N] citations. Explain UC Function calculations.
Never expose raw SDK objects or invent values, SQL results, or citations.
"""

REVISED_TEMPLATE = """You are the final Meridian analyst synthesizer.
Answer only from the completed step results. For Genie results, verbalize the
structured rows clearly, preserve ranking/order, state exact monetary values as
raw Japanese yen unless a conversion was performed, name relevant segments,
and preserve the [source: catalog.schema.table] provenance phrase. Disclose
synthetic data when a result says it is synthetic. For RAG results, preserve
real [source: filename, p.N] citations. Explain UC Function calculations.
Never expose raw SDK objects or invent values, SQL results, or citations.
If the completed evidence does not contain a requested fact, explicitly state
that it is unavailable in the provided sources. Do not speculate, infer a
missing value, or redirect the user to unrelated financial information.
"""


def validate_prompt_name(name: str) -> str:
    """Require a fully qualified Unity Catalog prompt name."""

    normalized = name.strip()
    if not normalized:
        raise ValueError("Prompt name must not be blank")
    if not re.fullmatch(
        r"[A-Za-z_][\w]*\.[A-Za-z_][\w]*\.[A-Za-z_][\w]*",
        normalized,
    ):
        raise ValueError("Prompt name must be catalog.schema.name")
    return normalized


def template_variables(template: str) -> list[str]:
    """Return sorted double-brace variables without changing the template."""

    return sorted(set(re.findall(r"\{\{\s*([A-Za-z_]\w*)\s*\}\}", template)))


def _configure_registry() -> None:
    import mlflow

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")


def list_versions(name: str = PROMPT_NAME) -> list[Any]:
    """Return all registered versions ordered numerically."""

    from mlflow import MlflowClient

    _configure_registry()
    normalized = validate_prompt_name(name)
    client = MlflowClient(registry_uri="databricks-uc")
    try:
        versions = list(client.search_prompt_versions(normalized))
    except Exception as exc:
        if "does not exist" in str(exc).lower() or "not_found" in str(exc).lower():
            return []
        raise
    return sorted(versions, key=lambda value: int(value.version))


def register_template(
    template: str,
    *,
    name: str = PROMPT_NAME,
    commit_message: str,
    lifecycle_label: str,
) -> Any:
    """Register a template once, reusing an exact existing version."""

    import mlflow

    normalized = validate_prompt_name(name)
    if not template.strip():
        raise ValueError("Prompt template must not be blank")
    for version in list_versions(normalized):
        if version.template == template:
            return version
    return mlflow.genai.register_prompt(
        name=normalized,
        template=template,
        commit_message=commit_message,
        tags={
            "assignment": "CS4603-PA4-extra-credit",
            "prompt_role": "multi-agent-synthesizer",
            "lifecycle_label": lifecycle_label,
        },
    )


def register_v1(name: str = PROMPT_NAME, *, initialize_alias: bool = True) -> Any:
    """Register the Part 3 baseline synthesizer and optionally initialize production."""

    version = register_template(
        BASELINE_TEMPLATE,
        name=name,
        commit_message="Part 3 baseline synthesizer",
        lifecycle_label="baseline",
    )
    if initialize_alias:
        try:
            load_prompt(name=name, selector=PRODUCTION_ALIAS)
        except Exception as exc:
            message = str(exc).lower()
            if not any(
                marker in message
                for marker in ("does not exist", "not found", "resource_does_not_exist")
            ):
                raise
            set_alias(int(version.version), name=name)
    return version


def register_v2(name: str = PROMPT_NAME) -> Any:
    """Register the unsupported-answer grounding revision."""

    return register_template(
        REVISED_TEMPLATE,
        name=name,
        commit_message=(
            "Require explicit source-bounded refusal for facts absent from evidence"
        ),
        lifecycle_label="revised",
    )


def set_alias(
    version: int,
    *,
    name: str = PROMPT_NAME,
    alias: str = PRODUCTION_ALIAS,
) -> None:
    """Move one alias to an existing positive prompt version."""

    import mlflow

    normalized = validate_prompt_name(name)
    if version < 1:
        raise ValueError("Prompt version must be positive")
    if not alias.strip():
        raise ValueError("Alias must not be blank")
    _configure_registry()
    mlflow.genai.set_prompt_alias(normalized, alias=alias.strip(), version=version)


def load_prompt(
    *,
    name: str = PROMPT_NAME,
    selector: str = PRODUCTION_ALIAS,
    cache_ttl_seconds: float = 0,
) -> Any:
    """Load a version or alias; zero TTL picks up alias moves per invocation."""

    import mlflow

    normalized = validate_prompt_name(name)
    selected = selector.strip()
    if not selected:
        raise ValueError("Prompt selector must not be blank")
    _configure_registry()
    marker = selected if selected.isdigit() else f"@{selected}"
    return mlflow.genai.load_prompt(
        f"prompts:/{normalized}/{marker}" if selected.isdigit() else f"prompts:/{normalized}{marker}",
        cache_ttl_seconds=cache_ttl_seconds,
    )


def demonstrate_alias_refresh(
    *,
    v1_version: int,
    v2_version: int,
    final_version: int,
    name: str = PROMPT_NAME,
    alias: str = PRODUCTION_ALIAS,
) -> dict[str, Any]:
    """Move, roll back, and finalize an alias in one unchanged app process."""

    spec = importlib.util.spec_from_file_location("part4_alias_graph", GRAPH_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load multi-agent graph: {GRAPH_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    os.environ[module.PROMPT_URI_ENV] = f"prompts:/{name}@{alias}"

    def observe(version: int) -> dict[str, Any]:
        set_alias(version, name=name, alias=alias)
        template = module.load_multi_synthesizer_prompt()
        return {
            "alias_target": version,
            "loaded_baseline": template == BASELINE_TEMPLATE,
            "loaded_revised": template == REVISED_TEMPLATE,
        }

    return {
        "prompt_name": name,
        "alias": alias,
        "same_process": True,
        "promotion": observe(v2_version),
        "rollback": observe(v1_version),
        "final": observe(final_version),
        "redeployed": False,
    }


def version_summary(version: Any) -> dict[str, Any]:
    """Return non-sensitive prompt metadata and the exact governed template."""

    return {
        "name": str(version.name),
        "version": int(version.version),
        "aliases": list(version.aliases or []),
        "commit_message": str(version.commit_message or ""),
        "creation_timestamp": str(version.creation_timestamp),
        "variables": template_variables(str(version.template)),
        "template": str(version.template),
        "uri": str(version.uri),
    }


def _metric(path: Path, name: str) -> float | None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    value = payload.get("canonical", {}).get(name)
    return float(value) if isinstance(value, (int, float)) else None


def choose_production_version(
    v1_metrics: dict[str, float | None],
    v2_metrics: dict[str, float | None],
    *,
    v1_version: int,
    v2_version: int,
) -> int:
    """Choose by safety-first lexicographic quality without favoring recency."""

    priority = (
        "refusal_correctness",
        "groundedness",
        "correctness",
        "context_relevance",
        "relevance",
    )

    def vector(metrics: dict[str, float | None]) -> tuple[float, ...]:
        return tuple(
            -math.inf if metrics.get(name) is None else float(metrics[name])
            for name in priority
        )

    return v2_version if vector(v2_metrics) > vector(v1_metrics) else v1_version


def compare_evaluations(
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Compare immutable prompt-v1/v2 outputs and recommend one alias target."""

    root = Path(results_dir)
    labels = ("prompt_v1", "prompt_v2")
    metadata = {
        label: json.loads(
            (root / label / "run_metadata.json").read_text(encoding="utf-8")
        )
        for label in labels
    }
    for key in ("dataset_sha256", "judge_config_sha256"):
        if metadata["prompt_v1"][key] != metadata["prompt_v2"][key]:
            raise ValueError(f"Prompt evaluation {key} values differ")
    metric_names = (
        "correctness",
        "groundedness",
        "relevance",
        "context_relevance",
        "route_correctness",
        "citation_presence",
        "refusal_correctness",
    )
    metrics = {
        label: {
            name: _metric(root / label / "metrics.json", name)
            for name in metric_names
        }
        for label in labels
    }
    aggregate = [
        {
            "metric": name,
            "prompt_v1": metrics["prompt_v1"][name],
            "prompt_v2": metrics["prompt_v2"][name],
            "delta": (
                None
                if metrics["prompt_v1"][name] is None
                or metrics["prompt_v2"][name] is None
                else metrics["prompt_v2"][name] - metrics["prompt_v1"][name]
            ),
        }
        for name in metric_names
    ]
    version_numbers = {
        label: int(metadata[label]["prompt_version"])
        for label in labels
    }
    chosen = choose_production_version(
        metrics["prompt_v1"],
        metrics["prompt_v2"],
        v1_version=version_numbers["prompt_v1"],
        v2_version=version_numbers["prompt_v2"],
    )
    result = {
        "dataset_sha256": metadata["prompt_v1"]["dataset_sha256"],
        "judge_config_sha256": metadata["prompt_v1"]["judge_config_sha256"],
        "runs": {label: metadata[label]["run_id"] for label in labels},
        "versions": version_numbers,
        "metrics": metrics,
        "aggregate": aggregate,
        "recommended_production_version": chosen,
    }
    comparison = root / "prompt_comparison"
    comparison.mkdir(parents=True, exist_ok=True)
    (comparison / "comparison.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with (comparison / "aggregate_delta.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate[0]))
        writer.writeheader()
        writer.writerows(aggregate)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--register-v1", action="store_true")
    action.add_argument("--register-v2", action="store_true")
    action.add_argument("--show-versions", action="store_true")
    action.add_argument("--promote", type=int)
    action.add_argument("--rollback", type=int)
    action.add_argument("--load", action="store_true")
    action.add_argument("--compare", action="store_true")
    action.add_argument("--demonstrate-alias-refresh", action="store_true")
    parser.add_argument("--name", default=PROMPT_NAME)
    parser.add_argument("--alias", default=PRODUCTION_ALIAS)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--v1-version", type=int, default=1)
    parser.add_argument("--v2-version", type=int, default=2)
    parser.add_argument("--final-version", type=int)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.register_v1:
            output = version_summary(register_v1(args.name))
        elif args.register_v2:
            output = version_summary(register_v2(args.name))
        elif args.show_versions:
            output = [version_summary(item) for item in list_versions(args.name)]
        elif args.promote is not None:
            set_alias(args.promote, name=args.name, alias=args.alias)
            output = version_summary(
                load_prompt(name=args.name, selector=args.alias)
            )
        elif args.rollback is not None:
            set_alias(args.rollback, name=args.name, alias=args.alias)
            output = version_summary(
                load_prompt(name=args.name, selector=args.alias)
            )
        elif args.load:
            output = version_summary(
                load_prompt(name=args.name, selector=args.alias)
            )
        elif args.compare:
            output = compare_evaluations(args.results_dir)
        else:
            if args.final_version is None:
                raise ValueError(
                    "--final-version is required with --demonstrate-alias-refresh"
                )
            output = demonstrate_alias_refresh(
                v1_version=args.v1_version,
                v2_version=args.v2_version,
                final_version=args.final_version,
                name=args.name,
                alias=args.alias,
            )
        BONUS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        action_name = (
            "register_v1"
            if args.register_v1
            else "register_v2"
            if args.register_v2
            else "show_versions"
            if args.show_versions
            else "promote"
            if args.promote is not None
            else "rollback"
            if args.rollback is not None
            else "load"
            if args.load
            else "compare"
            if args.compare
            else "alias_refresh"
        )
        (BONUS_RESULTS_DIR / f"prompt_{action_name}.json").write_text(
            json.dumps(output, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(output, indent=2, ensure_ascii=False))
    except Exception as exc:
        print(f"Prompt lifecycle operation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
