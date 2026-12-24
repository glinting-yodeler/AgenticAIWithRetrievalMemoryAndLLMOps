"""Create, curate, and inspect the Meridian AI/BI Genie Space.

Importing this module does not authenticate or mutate cloud resources. Use the
guarded CLI to create or update the one assignment-owned Space explicitly.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Any
from uuid import NAMESPACE_URL, uuid5

SPACE_TITLE = "Meridian Financial Analyst"
SPACE_DESCRIPTION = (
    "Answers structured financial questions about Meridian using governed Unity "
    "Catalog Delta tables, including segment revenue, operating income, margins, "
    "units sold, income-statement values, rankings, and fiscal-year comparisons."
)
SEGMENT_TABLE = "meridian_segment_financials"
INCOME_TABLE = "meridian_income_statement"
DEFAULT_WAREHOUSE_ID = "6a69acf5bc087d34"

GENERAL_INSTRUCTIONS = """- All monetary amounts are stored in raw Japanese yen.
- "FY2023" means fiscal_year = 2023; apply the analogous rule to other fiscal years.
- Segment revenue questions must use revenue_yen from meridian_segment_financials.
- Operating margin means operating_income_yen / revenue_yen * 100. Prefer the precomputed operating_margin_pct column when it is present.
- For rankings, order monetary values in descending order unless the user asks otherwise.
- Do not treat units_sold as available when it is null, and do not replace null units with zero.
- Use is_synthetic and derivation_notes when discussing constructed prior-year data. Explicitly disclose synthetic values.
- Do not mix segment revenue with income-statement line items.
- Use source_reference when provenance is useful.
- Return exact values and clearly state that monetary results are raw Japanese yen.
- Use both FY2022 and FY2023 for year-over-year comparisons.
- Do not invent data that is absent from the governed tables."""

SEGMENT_RANKING_QUESTION = "Rank Meridian's FY2023 segments by revenue."
SEGMENT_RANKING_SQL = """SELECT
  segment,
  revenue_yen
FROM cs4603.default.meridian_segment_financials
WHERE fiscal_year = 2023
ORDER BY revenue_yen DESC;"""

YOY_QUESTION = "What was the year-over-year revenue growth for each segment from FY2022 to FY2023?"
YOY_SQL = """WITH revenue_by_year AS (
  SELECT
    segment,
    MAX(CASE WHEN fiscal_year = 2022 THEN revenue_yen END) AS prior_year_revenue_yen,
    MAX(CASE WHEN fiscal_year = 2023 THEN revenue_yen END) AS current_year_revenue_yen
  FROM cs4603.default.meridian_segment_financials
  WHERE fiscal_year IN (2022, 2023)
  GROUP BY segment
)
SELECT
  segment,
  prior_year_revenue_yen,
  current_year_revenue_yen,
  current_year_revenue_yen - prior_year_revenue_yen AS absolute_change_yen,
  CASE
    WHEN prior_year_revenue_yen = 0 THEN NULL
    ELSE (current_year_revenue_yen - prior_year_revenue_yen)
      / prior_year_revenue_yen * 100
  END AS percentage_change
FROM revenue_by_year
WHERE prior_year_revenue_yen IS NOT NULL
  AND current_year_revenue_yen IS NOT NULL
ORDER BY absolute_change_yen DESC;"""

MARGIN_RANKING_QUESTION = "Rank FY2023 segments by operating margin."
MARGIN_RANKING_SQL = """SELECT
  segment,
  operating_margin_pct
FROM cs4603.default.meridian_segment_financials
WHERE fiscal_year = 2023
ORDER BY operating_margin_pct DESC;"""

TRUSTED_QUERIES = (
    (SEGMENT_RANKING_QUESTION, SEGMENT_RANKING_SQL),
    (YOY_QUESTION, YOY_SQL),
    (MARGIN_RANKING_QUESTION, MARGIN_RANKING_SQL),
)

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class SpaceInspection:
    """Non-sensitive summary of a real Genie Space."""

    space_id: str
    title: str
    description: str
    warehouse_id: str
    tables: tuple[str, ...]
    instruction_count: int
    trusted_query_count: int


def _component_id(kind: str, content: str) -> str:
    """Return a stable, valid 32-character hex component identifier."""

    return uuid5(NAMESPACE_URL, f"cs4603-meridian-genie:{kind}:{content}").hex


def _validate_namespace(catalog: str, schema: str) -> None:
    if not _IDENTIFIER.fullmatch(catalog or ""):
        raise ValueError("Catalog must be a non-empty SQL identifier")
    if not _IDENTIFIER.fullmatch(schema or ""):
        raise ValueError("Schema must be a non-empty SQL identifier")


def governed_tables(catalog: str, schema: str) -> tuple[str, str]:
    """Return the exact two Task 2.1 tables used by the Space."""

    _validate_namespace(catalog, schema)
    return (
        f"{catalog}.{schema}.{SEGMENT_TABLE}",
        f"{catalog}.{schema}.{INCOME_TABLE}",
    )


def build_serialized_space(catalog: str, schema: str) -> str:
    """Build the version-2 serialized Genie configuration."""

    segment_table, income_table = governed_tables(catalog, schema)
    sample_questions = [
        SEGMENT_RANKING_QUESTION,
        "Which segment had the highest operating margin in FY2023?",
        "Which segment had the largest revenue increase from FY2022 to FY2023?",
    ]
    example_queries = [
        {
            "id": _component_id("example", question),
            "question": [question],
            "sql": [sql],
        }
        for question, sql in TRUSTED_QUERIES
    ]
    example_queries.sort(key=lambda entry: entry["id"])
    benchmark_queries = [
        {
            "id": _component_id("benchmark", question),
            "question": [question],
            "answer": [{"format": "SQL", "content": [sql]}],
        }
        for question, sql in TRUSTED_QUERIES
    ]
    benchmark_queries.sort(key=lambda entry: entry["id"])
    configured_samples = [
        {
            "id": _component_id("sample", question),
            "question": [question],
        }
        for question in sample_questions
    ]
    configured_samples.sort(key=lambda entry: entry["id"])
    payload = {
        "version": 2,
        "config": {"sample_questions": configured_samples},
        "data_sources": {
            "tables": [
                {
                    "identifier": income_table,
                    "description": [
                        "One row per fiscal_year and normalized consolidated "
                        "statement line_item. amount_yen is raw Japanese yen and "
                        "expenses are negative. source_reference, is_synthetic, "
                        "and derivation_notes record provenance and derivation."
                    ],
                },
                {
                    "identifier": segment_table,
                    "description": [
                        "One row per fiscal_year and Meridian reportable segment. "
                        "revenue_yen and operating_income_yen are raw Japanese yen; "
                        "operating_margin_pct is a percentage value; units_sold is "
                        "nullable for non-product segments. source_reference, "
                        "is_synthetic, and derivation_notes record provenance and "
                        "constructed prior-year allocations."
                    ],
                },
            ]
        },
        "instructions": {
            "text_instructions": [
                {
                    "id": _component_id("instructions", GENERAL_INSTRUCTIONS),
                    "content": [GENERAL_INSTRUCTIONS],
                }
            ],
            "example_question_sqls": example_queries,
        },
        "benchmarks": {"questions": benchmark_queries},
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def parse_space(space: Any) -> SpaceInspection:
    """Parse an SDK GenieSpace into a compact inspection record."""

    raw = getattr(space, "serialized_space", None)
    payload = json.loads(raw) if raw else {}
    tables = tuple(
        entry.get("identifier", "") for entry in payload.get("data_sources", {}).get("tables", [])
    )
    instructions = payload.get("instructions", {})
    return SpaceInspection(
        space_id=str(getattr(space, "space_id", "") or ""),
        title=str(getattr(space, "title", "") or ""),
        description=str(getattr(space, "description", "") or ""),
        warehouse_id=str(getattr(space, "warehouse_id", "") or ""),
        tables=tables,
        instruction_count=len(instructions.get("text_instructions", [])),
        trusted_query_count=len(instructions.get("example_question_sqls", [])),
    )


def validate_table_metadata(workspace: Any, catalog: str, schema: str) -> None:
    """Require both governed tables and complete UC comments before curation."""

    for table_name in governed_tables(catalog, schema):
        table = workspace.tables.get(table_name)
        if not getattr(table, "comment", None):
            raise RuntimeError(f"Table comment is missing: {table_name}")
        columns = list(getattr(table, "columns", None) or [])
        missing = [column.name for column in columns if not column.comment]
        if missing:
            raise RuntimeError(
                f"Column comments are missing for {table_name}: {', '.join(missing)}"
            )


def find_space_by_title(workspace: Any, title: str = SPACE_TITLE) -> Any | None:
    """Return the unique Space with the requested title, if present."""

    response = workspace.genie.list_spaces(page_size=100)
    matches = [space for space in (response.spaces or []) if space.title == title]
    if len(matches) > 1:
        identifiers = ", ".join(str(space.space_id) for space in matches)
        raise RuntimeError(f"Duplicate Genie Spaces named {title!r}: {identifiers}")
    return matches[0] if matches else None


def ensure_space(
    workspace: Any,
    *,
    catalog: str,
    schema: str,
    warehouse_id: str,
) -> SpaceInspection:
    """Create or safely update the one Meridian Genie Space."""

    validate_table_metadata(workspace, catalog, schema)
    workspace.warehouses.get(warehouse_id)
    serialized = build_serialized_space(catalog, schema)
    existing = find_space_by_title(workspace)
    if existing is None:
        user_name = workspace.current_user.me().user_name
        print(f"Creating Genie Space {SPACE_TITLE!r} ...")
        space = workspace.genie.create_space(
            warehouse_id=warehouse_id,
            serialized_space=serialized,
            title=SPACE_TITLE,
            description=SPACE_DESCRIPTION,
            parent_path=f"/Users/{user_name}",
        )
    else:
        current = workspace.genie.get_space(
            existing.space_id,
            include_serialized_space=True,
        )
        print(f"Updating existing Genie Space {current.space_id} ...")
        space = workspace.genie.update_space(
            current.space_id,
            warehouse_id=warehouse_id,
            serialized_space=serialized,
            title=SPACE_TITLE,
            description=SPACE_DESCRIPTION,
            etag=current.etag,
        )
    detailed = workspace.genie.get_space(
        space.space_id,
        include_serialized_space=True,
    )
    inspection = parse_space(detailed)
    expected_tables = tuple(sorted(governed_tables(catalog, schema)))
    if inspection.tables != expected_tables:
        raise RuntimeError(
            f"Genie Space tables do not match: {inspection.tables} != {expected_tables}"
        )
    if inspection.trusted_query_count < 2:
        raise RuntimeError("Genie Space has fewer than two trusted SQL examples")
    return inspection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensure", action="store_true", help="create or update the Space")
    parser.add_argument("--inspect", action="store_true", help="inspect the configured Space")
    parser.add_argument(
        "--warehouse-id",
        default=os.getenv("EC_SQL_WAREHOUSE_ID", DEFAULT_WAREHOUSE_ID),
    )
    args = parser.parse_args()
    if not (args.ensure or args.inspect):
        parser.error("choose --ensure or --inspect")

    catalog = os.getenv("EC_CATALOG", "").strip()
    schema = os.getenv("EC_SCHEMA", "").strip()
    _validate_namespace(catalog, schema)

    from databricks.sdk import WorkspaceClient

    profile = os.getenv("DATABRICKS_CONFIG_PROFILE", "DEFAULT")
    workspace = WorkspaceClient(profile=profile)
    if args.ensure:
        inspection = ensure_space(
            workspace,
            catalog=catalog,
            schema=schema,
            warehouse_id=args.warehouse_id,
        )
    else:
        configured_id = os.getenv("EC_GENIE_SPACE_ID", "").strip()
        if not configured_id:
            raise ValueError("Missing required configuration: EC_GENIE_SPACE_ID")
        inspection = parse_space(
            workspace.genie.get_space(
                configured_id,
                include_serialized_space=True,
            )
        )
    print(json.dumps(inspection.__dict__, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Genie Space operation failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
