"""Build and verify governed Meridian Delta tables for Part 2, Task 2.1.

All source rows and validations are pure Python. Databricks clients are created
only by explicit create/verify CLI paths, so importing this module is safe.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

SEGMENT_TABLE = "meridian_segment_financials"
INCOME_TABLE = "meridian_income_statement"
YEN_PER_BILLION = 1_000_000_000
EXPECTED_CONSOLIDATED = {
    2022: {"net_revenue": 14_550 * YEN_PER_BILLION, "operating_profit": 905 * YEN_PER_BILLION},
    2023: {"net_revenue": 16_910 * YEN_PER_BILLION, "operating_profit": 1_124 * YEN_PER_BILLION},
}

SEGMENT_COLUMNS = (
    "fiscal_year",
    "segment",
    "revenue_yen",
    "operating_income_yen",
    "units_sold",
    "operating_margin_pct",
    "source_reference",
    "is_synthetic",
    "derivation_notes",
)
INCOME_COLUMNS = (
    "fiscal_year",
    "line_item",
    "amount_yen",
    "source_reference",
    "is_synthetic",
    "derivation_notes",
)

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _billions(value: int) -> int:
    return value * YEN_PER_BILLION


def _margin(operating_income_yen: int, revenue_yen: int) -> float:
    if revenue_yen == 0:
        raise ValueError("Operating margin is undefined when revenue is zero")
    return operating_income_yen / revenue_yen * 100


def build_segment_rows() -> list[dict[str, object]]:
    """Return two-year segment rows in raw yen with explicit provenance."""

    reported_2023 = [
        ("Automobile", 12_900, 560, 4_070_000),
        ("Motorcycle", 2_510, 360, 18_500_000),
        ("Financial Services", 1_100, 180, None),
        ("Power Products & Other", 400, 24, None),
    ]
    synthetic_2022 = [
        ("Automobile", 11_000, 430, 3_680_000),
        ("Motorcycle", 2_200, 300, 17_000_000),
        ("Financial Services", 1_000, 155, None),
        ("Power Products & Other", 350, 20, None),
    ]

    rows: list[dict[str, object]] = []
    for segment, revenue_billion, income_billion, units_sold in synthetic_2022:
        revenue_yen = _billions(revenue_billion)
        operating_income_yen = _billions(income_billion)
        unit_note = (
            "Automobile units use the directly reported FY2022 global vehicle total; "
            if segment == "Automobile"
            else "Motorcycle units are a synthetic estimate; "
            if segment == "Motorcycle"
            else ""
        )
        rows.append(
            {
                "fiscal_year": 2022,
                "segment": segment,
                "revenue_yen": revenue_yen,
                "operating_income_yen": operating_income_yen,
                "units_sold": units_sold,
                "operating_margin_pct": _margin(operating_income_yen, revenue_yen),
                "source_reference": (
                    "Annual Report PDF p.4 (FY2022 consolidated totals); "
                    "PDF p.3 (vehicle units where applicable)"
                ),
                "is_synthetic": True,
                "derivation_notes": (
                    f"{unit_note}FY2022 segment revenue and operating income are a "
                    "synthetic allocation because the report supplies only FY2023 "
                    "segment detail. The four rows reconcile exactly to directly "
                    "reported FY2022 consolidated revenue of ¥14,550B and operating "
                    "profit of ¥905B. Margin is operating income / revenue * 100."
                ),
            }
        )

    for segment, revenue_billion, income_billion, units_sold in reported_2023:
        revenue_yen = _billions(revenue_billion)
        operating_income_yen = _billions(income_billion)
        unit_note = (
            "Units use the directly reported global vehicle total. "
            if segment == "Automobile"
            else "Units use the directly reported motorcycle total. "
            if segment == "Motorcycle"
            else "Units are not applicable and remain null. "
        )
        rows.append(
            {
                "fiscal_year": 2023,
                "segment": segment,
                "revenue_yen": revenue_yen,
                "operating_income_yen": operating_income_yen,
                "units_sold": units_sold,
                "operating_margin_pct": _margin(operating_income_yen, revenue_yen),
                "source_reference": (
                    "Annual Report PDF p.7, Segment Information; "
                    "PDF p.6, About Meridian (units where applicable)"
                ),
                "is_synthetic": False,
                "derivation_notes": (
                    f"{unit_note}Monetary figures are directly reported in ¥ billions "
                    "and converted to raw yen by multiplying by 1e9. Margin is "
                    "operating income / revenue * 100."
                ),
            }
        )
    return rows


def build_income_statement_rows() -> list[dict[str, object]]:
    """Return directly reported FY2022/FY2023 statement rows in raw yen."""

    values = {
        "Net revenue": (14_550, 16_910),
        "Cost of sales": (-11_780, -13_560),
        "Gross profit": (2_770, 3_350),
        "SG&A expenses": (-1_050, -1_346),
        "R&D expense": (-815, -880),
        "Operating profit": (905, 1_124),
        "Finance income, net": (62, 78),
        "Share of profit of associates": (140, 168),
        "Profit before tax": (1_107, 1_370),
        "Income tax expense": (-360, -233),
        "Profit for the year": (747, 1_137),
        "Net income attributable to owners": (707, 1_107),
        "Net income attributable to NCI": (40, 30),
    }
    rows = []
    for line_item, (fy2022, fy2023) in values.items():
        for fiscal_year, amount_billion in ((2022, fy2022), (2023, fy2023)):
            rows.append(
                {
                    "fiscal_year": fiscal_year,
                    "line_item": line_item,
                    "amount_yen": _billions(amount_billion),
                    "source_reference": (
                        "Annual Report PDF p.5, Consolidated Statement of Operations"
                    ),
                    "is_synthetic": False,
                    "derivation_notes": (
                        "Directly reported in ¥ billions; converted to raw yen by "
                        "multiplying by 1e9. Parentheses are stored as negative amounts."
                    ),
                }
            )
    return rows


def _require_keys(row: dict[str, object], columns: tuple[str, ...], label: str) -> None:
    missing = [column for column in columns if column not in row]
    if missing:
        raise ValueError(f"{label} row is missing required fields: {', '.join(missing)}")


def _validate_years(rows: list[dict[str, object]], label: str) -> set[int]:
    years = {row["fiscal_year"] for row in rows}
    if len(years) < 2:
        raise ValueError(f"{label} must contain at least two fiscal years")
    if any(
        not isinstance(year, int) or isinstance(year, bool) or not 1000 <= year <= 9999
        for year in years
    ):
        raise ValueError(f"{label} fiscal years must be four-digit integers")
    return years


def _validate_synthetic_provenance(row: dict[str, object], label: str) -> None:
    flag = row["is_synthetic"]
    if not isinstance(flag, bool):
        raise ValueError(f"{label} is_synthetic must be a boolean")
    notes = str(row["derivation_notes"]).strip()
    if flag and (not notes or "synthetic" not in notes.lower()):
        raise ValueError(
            f"{label} synthetic rows require derivation notes that identify them as synthetic"
        )
    if not str(row["source_reference"]).strip():
        raise ValueError(f"{label} source_reference must not be empty")


def validate_segment_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    """Validate segment grain, formulas, provenance, and two-year coverage."""

    if not rows:
        raise ValueError("Segment rows must not be empty")
    keys = []
    per_year: Counter[int] = Counter()
    for row in rows:
        _require_keys(row, SEGMENT_COLUMNS, "Segment")
        _validate_synthetic_provenance(row, "Segment")
        year = row["fiscal_year"]
        segment = str(row["segment"]).strip()
        if not segment:
            raise ValueError("Segment name must not be empty")
        revenue = row["revenue_yen"]
        income = row["operating_income_yen"]
        margin = row["operating_margin_pct"]
        units = row["units_sold"]
        if not isinstance(revenue, (int, float)) or isinstance(revenue, bool) or revenue < 0:
            raise ValueError("Segment revenue_yen must be numeric and non-negative")
        if not isinstance(income, (int, float)) or isinstance(income, bool):
            raise ValueError("Segment operating_income_yen must be numeric")
        if revenue == 0:
            raise ValueError("Segment revenue_yen must be non-zero for margin calculation")
        expected_margin = income / revenue * 100
        if not isinstance(margin, (int, float)) or not math.isclose(
            margin, expected_margin, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError("Segment operating_margin_pct does not match its formula")
        if units is not None and (
            not isinstance(units, int) or isinstance(units, bool) or units < 0
        ):
            raise ValueError("Segment units_sold must be null or a non-negative integer")
        keys.append((year, segment))
        per_year[year] += 1

    years = _validate_years(rows, "Segment data")
    duplicates = [key for key, count in Counter(keys).items() if count > 1]
    if duplicates:
        raise ValueError(f"Duplicate segment logical keys: {duplicates}")
    if any(per_year[year] < 2 for year in years):
        raise ValueError("Each fiscal year must contain at least two segments")
    return {
        "row_count": len(rows),
        "fiscal_years": sorted(years),
        "logical_keys_unique": True,
        "margins_valid": True,
        "synthetic_rows": sum(bool(row["is_synthetic"]) for row in rows),
    }


def validate_income_statement_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    """Validate income-statement grain, types, provenance, and coverage."""

    if not rows:
        raise ValueError("Income-statement rows must not be empty")
    keys = []
    for row in rows:
        _require_keys(row, INCOME_COLUMNS, "Income-statement")
        _validate_synthetic_provenance(row, "Income-statement")
        line_item = str(row["line_item"]).strip()
        if not line_item:
            raise ValueError("Income-statement line_item must not be empty")
        amount = row["amount_yen"]
        if not isinstance(amount, (int, float)) or isinstance(amount, bool):
            raise ValueError("Income-statement amount_yen must be numeric")
        keys.append((row["fiscal_year"], line_item))

    years = _validate_years(rows, "Income-statement data")
    duplicates = [key for key, count in Counter(keys).items() if count > 1]
    if duplicates:
        raise ValueError(f"Duplicate income-statement logical keys: {duplicates}")
    return {
        "row_count": len(rows),
        "fiscal_years": sorted(years),
        "logical_keys_unique": True,
        "synthetic_rows": sum(bool(row["is_synthetic"]) for row in rows),
    }


def reconcile_rows(
    segment_rows: list[dict[str, object]],
    income_rows: list[dict[str, object]],
) -> dict[str, object]:
    """Reconcile segment totals and known PA4 facts to directly reported rows."""

    segment_totals: dict[int, dict[str, int]] = {}
    for year in sorted(EXPECTED_CONSOLIDATED):
        matching = [row for row in segment_rows if row["fiscal_year"] == year]
        segment_totals[year] = {
            "net_revenue": int(sum(row["revenue_yen"] for row in matching)),
            "operating_profit": int(sum(row["operating_income_yen"] for row in matching)),
        }
        if segment_totals[year] != EXPECTED_CONSOLIDATED[year]:
            raise ValueError(
                f"Segment totals for FY{year} do not reconcile: "
                f"{segment_totals[year]} != {EXPECTED_CONSOLIDATED[year]}"
            )

    income_lookup = {
        (row["fiscal_year"], row["line_item"]): row["amount_yen"] for row in income_rows
    }
    for year, expected in EXPECTED_CONSOLIDATED.items():
        if income_lookup[(year, "Net revenue")] != expected["net_revenue"]:
            raise ValueError(f"FY{year} income-statement net revenue does not reconcile")
        if income_lookup[(year, "Operating profit")] != expected["operating_profit"]:
            raise ValueError(f"FY{year} income-statement operating profit does not reconcile")
    if income_lookup[(2023, "Net income attributable to owners")] != _billions(1_107):
        raise ValueError("FY2023 net income does not match the report/PA4 fact")
    if _billions(16_910) / 1_000_000_000_000 != 16.91:
        raise ValueError("Raw-yen to trillion-yen conversion is inconsistent")
    return {
        "segment_totals": segment_totals,
        "fy2023_net_revenue_yen": income_lookup[(2023, "Net revenue")],
        "fy2023_net_income_owners_yen": income_lookup[(2023, "Net income attributable to owners")],
        "raw_yen_to_trillion_check": 16.91,
        "passed": True,
    }


def validate_all_data() -> dict[str, object]:
    """Build and validate all rows without requiring Databricks."""

    segment_rows = build_segment_rows()
    income_rows = build_income_statement_rows()
    return {
        "segment": validate_segment_rows(segment_rows),
        "income_statement": validate_income_statement_rows(income_rows),
        "reconciliation": reconcile_rows(segment_rows, income_rows),
    }


def _validate_namespace(catalog: str, schema: str) -> None:
    if not _IDENTIFIER.fullmatch(catalog or ""):
        raise ValueError("Catalog must be a non-empty SQL identifier")
    if not _IDENTIFIER.fullmatch(schema or ""):
        raise ValueError("Schema must be a non-empty SQL identifier")


def table_names(catalog: str, schema: str) -> tuple[str, str]:
    """Return the only two table names this module may replace."""

    _validate_namespace(catalog, schema)
    return (
        f"{catalog}.{schema}.{SEGMENT_TABLE}",
        f"{catalog}.{schema}.{INCOME_TABLE}",
    )


def _sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _segment_ddl(name: str) -> str:
    return f"""
CREATE OR REPLACE TABLE {name} (
  fiscal_year INT COMMENT 'Meridian fiscal year represented as a four-digit year and ending March 31.',
  segment STRING COMMENT 'Normalized name of one Meridian reportable business segment.',
  revenue_yen DECIMAL(20,0) COMMENT 'Segment revenue in raw Japanese yen.',
  operating_income_yen DECIMAL(20,0) COMMENT 'Segment operating income in raw Japanese yen.',
  units_sold BIGINT COMMENT 'Units sold for product segments; null when units are not applicable or not reported.',
  operating_margin_pct DOUBLE COMMENT 'Operating income divided by revenue, multiplied by 100; 6.0 means 6 percent.',
  source_reference STRING COMMENT 'Annual-report page and section supporting the row or its reported control total.',
  is_synthetic BOOLEAN COMMENT 'True only when the row was constructed because the report lacks a prior-year segment breakdown.',
  derivation_notes STRING COMMENT 'Conversion, formula, and synthetic-allocation notes needed to interpret the row.'
)
USING DELTA
COMMENT 'Meridian segment financials at one row per fiscal year and reportable segment. Monetary values are raw Japanese yen; FY2022 segment allocations are explicitly synthetic.'
""".strip()


def _income_ddl(name: str) -> str:
    return f"""
CREATE OR REPLACE TABLE {name} (
  fiscal_year INT COMMENT 'Meridian fiscal year represented as a four-digit year and ending March 31.',
  line_item STRING COMMENT 'Normalized consolidated statement-of-operations line-item name.',
  amount_yen DECIMAL(20,0) COMMENT 'Reported line-item amount in raw Japanese yen; expenses shown in parentheses are negative.',
  source_reference STRING COMMENT 'Annual-report page and section from which the value was obtained.',
  is_synthetic BOOLEAN COMMENT 'True only when a value was constructed because the report did not provide it.',
  derivation_notes STRING COMMENT 'Unit conversion and any derivation or synthetic-data assumptions for the row.'
)
USING DELTA
COMMENT 'Meridian consolidated statement of operations at one row per fiscal year and line item. Monetary values are raw Japanese yen.'
""".strip()


def _segment_insert(name: str, rows: list[dict[str, object]]) -> str:
    values = []
    for row in rows:
        units = "NULL" if row["units_sold"] is None else str(row["units_sold"])
        values.append(
            "("
            f"{row['fiscal_year']}, {_sql_string(str(row['segment']))}, "
            f"{row['revenue_yen']}, {row['operating_income_yen']}, {units}, "
            f"{row['operating_margin_pct']!r}, "
            f"{_sql_string(str(row['source_reference']))}, "
            f"{str(row['is_synthetic']).upper()}, "
            f"{_sql_string(str(row['derivation_notes']))}"
            ")"
        )
    return f"INSERT INTO {name} VALUES\n  " + ",\n  ".join(values)


def _income_insert(name: str, rows: list[dict[str, object]]) -> str:
    values = []
    for row in rows:
        values.append(
            "("
            f"{row['fiscal_year']}, {_sql_string(str(row['line_item']))}, "
            f"{row['amount_yen']}, {_sql_string(str(row['source_reference']))}, "
            f"{str(row['is_synthetic']).upper()}, "
            f"{_sql_string(str(row['derivation_notes']))}"
            ")"
        )
    return f"INSERT INTO {name} VALUES\n  " + ",\n  ".join(values)


def _execute_sql(
    workspace: Any,
    warehouse_id: str,
    statement: str,
    *,
    catalog: str,
    schema: str,
) -> Any:
    from databricks.sdk.service.sql import StatementState

    response = workspace.statement_execution.execute_statement(
        statement=statement,
        warehouse_id=warehouse_id,
        catalog=catalog,
        schema=schema,
        wait_timeout="50s",
    )
    while response.status and response.status.state in {
        StatementState.PENDING,
        StatementState.RUNNING,
    }:
        time.sleep(2)
        response = workspace.statement_execution.get_statement(response.statement_id)
    state = response.status.state if response.status else None
    if state != StatementState.SUCCEEDED:
        detail = getattr(response.status, "error", None)
        raise RuntimeError(f"SQL statement failed with state {state}: {detail}")
    return response


def _response_rows(response: Any) -> list[dict[str, object]]:
    columns = [
        column.name
        for column in (
            getattr(getattr(response, "manifest", None), "schema", None).columns
            if getattr(getattr(response, "manifest", None), "schema", None)
            else []
        )
    ]
    data = getattr(getattr(response, "result", None), "data_array", None) or []
    return [dict(zip(columns, row, strict=False)) for row in data]


def resolve_warehouse_id(workspace: Any, configured: str = "") -> str:
    """Use a configured or existing SQL warehouse without creating a new one."""

    if configured.strip():
        workspace.warehouses.get(configured.strip())
        return configured.strip()
    candidates = list(workspace.warehouses.list())
    if not candidates:
        raise RuntimeError(
            "No SQL warehouse exists. Set EC_SQL_WAREHOUSE_ID to an existing warehouse."
        )
    serverless = [item for item in candidates if item.enable_serverless_compute]
    selected = (serverless or candidates)[0]
    if not selected.id:
        raise RuntimeError("The selected SQL warehouse has no ID")
    return selected.id


def create_tables(
    catalog: str,
    schema: str,
    *,
    workspace: Any,
    warehouse_id: str,
) -> list[str]:
    """Replace only the two assignment-owned Delta tables after validation."""

    validation = validate_all_data()
    if not validation["reconciliation"]["passed"]:
        raise RuntimeError("Local reconciliation did not pass")
    segment_name, income_name = table_names(catalog, schema)
    segment_rows = build_segment_rows()
    income_rows = build_income_statement_rows()
    statements = [
        (segment_name, _segment_ddl(segment_name)),
        (segment_name, _segment_insert(segment_name, segment_rows)),
        (income_name, _income_ddl(income_name)),
        (income_name, _income_insert(income_name, income_rows)),
    ]
    for target, statement in statements:
        print(f"Executing reviewed SQL for {target} ...")
        _execute_sql(
            workspace,
            warehouse_id,
            statement,
            catalog=catalog,
            schema=schema,
        )
    return [segment_name, income_name]


def verify_tables(
    catalog: str,
    schema: str,
    *,
    workspace: Any,
    warehouse_id: str,
) -> dict[str, object]:
    """Return metadata and SQL data-quality evidence for both Delta tables."""

    segment_name, income_name = table_names(catalog, schema)
    evidence: dict[str, object] = {"tables": {}}
    for name in (segment_name, income_name):
        metadata = workspace.tables.get(name)
        columns = list(metadata.columns or [])
        missing_comments = [column.name for column in columns if not column.comment]
        if not metadata.comment:
            raise RuntimeError(f"Table comment is missing for {name}")
        if missing_comments:
            raise RuntimeError(f"Column comments are missing for {name}: {missing_comments}")
        format_value = getattr(metadata.data_source_format, "value", metadata.data_source_format)
        if str(format_value).upper() != "DELTA":
            raise RuntimeError(f"{name} is not Delta format: {format_value}")
        grants = workspace.grants.get("table", name).as_dict()
        evidence["tables"][name] = {
            "owner": metadata.owner,
            "table_type": getattr(metadata.table_type, "value", metadata.table_type),
            "data_source_format": format_value,
            "comment": metadata.comment,
            "columns": [
                {
                    "name": column.name,
                    "type": column.type_text,
                    "comment": column.comment,
                }
                for column in columns
            ],
            "grants": grants,
        }

    queries = {
        "segment_row_count": f"SELECT COUNT(*) AS row_count FROM {segment_name}",
        "income_row_count": f"SELECT COUNT(*) AS row_count FROM {income_name}",
        "segment_years": (f"SELECT DISTINCT fiscal_year FROM {segment_name} ORDER BY fiscal_year"),
        "income_years": (f"SELECT DISTINCT fiscal_year FROM {income_name} ORDER BY fiscal_year"),
        "segment_duplicates": f"""
SELECT fiscal_year, segment, COUNT(*) AS duplicate_count
FROM {segment_name}
GROUP BY fiscal_year, segment
HAVING COUNT(*) > 1
""".strip(),
        "income_duplicates": f"""
SELECT fiscal_year, line_item, COUNT(*) AS duplicate_count
FROM {income_name}
GROUP BY fiscal_year, line_item
HAVING COUNT(*) > 1
""".strip(),
        "segment_reconciliation": f"""
SELECT fiscal_year,
       SUM(revenue_yen) AS segment_revenue_total_yen,
       SUM(operating_income_yen) AS segment_operating_income_total_yen
FROM {segment_name}
GROUP BY fiscal_year
ORDER BY fiscal_year
""".strip(),
        "known_facts": f"""
SELECT fiscal_year, line_item, amount_yen
FROM {income_name}
WHERE (fiscal_year = 2023 AND line_item IN ('Net revenue', 'Net income attributable to owners'))
   OR (fiscal_year = 2022 AND line_item IN ('Net revenue', 'Operating profit'))
ORDER BY fiscal_year, line_item
""".strip(),
        "segment_sample": (f"SELECT * FROM {segment_name} ORDER BY fiscal_year, revenue_yen DESC"),
        "income_sample": (f"SELECT * FROM {income_name} ORDER BY fiscal_year, line_item"),
        "describe_segment": f"DESCRIBE TABLE EXTENDED {segment_name}",
        "describe_income": f"DESCRIBE TABLE EXTENDED {income_name}",
        "show_create_segment": f"SHOW CREATE TABLE {segment_name}",
        "show_create_income": f"SHOW CREATE TABLE {income_name}",
        "show_grants_segment": f"SHOW GRANTS ON TABLE {segment_name}",
        "show_grants_income": f"SHOW GRANTS ON TABLE {income_name}",
    }
    evidence["queries"] = {}
    for label, statement in queries.items():
        response = _execute_sql(
            workspace,
            warehouse_id,
            statement,
            catalog=catalog,
            schema=schema,
        )
        evidence["queries"][label] = _response_rows(response)

    if evidence["queries"]["segment_duplicates"]:
        raise RuntimeError("Segment duplicate-key verification failed")
    if evidence["queries"]["income_duplicates"]:
        raise RuntimeError("Income-statement duplicate-key verification failed")
    return evidence


def _load_shared_config():
    path = Path(__file__).resolve().parents[1] / "config.py"
    spec = importlib.util.spec_from_file_location("extra_credit_config_tables", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load shared configuration: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="run local validation")
    parser.add_argument("--create", action="store_true", help="replace the two tables")
    parser.add_argument("--verify", action="store_true", help="verify cloud tables")
    parser.add_argument("--warehouse-id", default=os.getenv("EC_SQL_WAREHOUSE_ID", ""))
    args = parser.parse_args()

    validation = validate_all_data()
    print(f"Local validation passed: {validation}")
    if not (args.create or args.verify):
        return

    shared = _load_shared_config()
    shared.validate_config(["catalog", "schema"])
    if (shared.CATALOG, shared.SCHEMA) != ("cs4603", "default"):
        raise ValueError("Task 2.1 is scoped to catalog cs4603 and schema default")

    from databricks.sdk import WorkspaceClient

    profile = os.getenv("DATABRICKS_CONFIG_PROFILE", "DEFAULT")
    workspace = WorkspaceClient(profile=profile)
    warehouse_id = resolve_warehouse_id(workspace, args.warehouse_id)
    print(f"Using existing SQL warehouse: {warehouse_id}")
    if args.create:
        names = create_tables(
            shared.CATALOG,
            shared.SCHEMA,
            workspace=workspace,
            warehouse_id=warehouse_id,
        )
        print(f"Created/replaced assignment tables: {', '.join(names)}")
    if args.verify:
        verification = verify_tables(
            shared.CATALOG,
            shared.SCHEMA,
            workspace=workspace,
            warehouse_id=warehouse_id,
        )
        print(f"Verification passed: {verification}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Table operation failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
