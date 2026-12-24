"""Register and directly verify PA4 math tools as Unity Catalog functions.

The pure function definitions in this module are safe to import and test locally.
Databricks dependencies, authentication, and cloud mutations are reached only through
explicit registration or verification calls, or through the command-line entry point.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import Protocol


def growth_rate(start_value: float, rate: float, years: float) -> float:
    """Project a value using compound annual growth.

    Calculates ``start_value * (1 + rate) ** years``. The returned value uses
    the same unit and scale as ``start_value``; for example, an input measured
    in trillions of yen produces a result in trillions of yen.

    Args:
        start_value: Starting numeric value in any consistent unit or scale.
        rate: Annual growth rate expressed as a decimal, where ``0.08`` means
            8% and ``-0.08`` means an 8% annual decline.
        years: Number of years to compound. Zero returns ``start_value``.

    Returns:
        The projected value after compounding for ``years`` years, in the same
        unit and scale as ``start_value``.

    Raises:
        ValueError: If the supplied values produce a non-real result.
        OverflowError: If the projected value exceeds floating-point range.
    """
    projected = start_value * (1 + rate) ** years
    if isinstance(projected, complex):
        raise ValueError("growth_rate inputs must produce a real-valued result")
    return float(projected)


def percentage_change(old_value: float, new_value: float) -> float:
    """Calculate percentage change from a baseline to a new value.

    Calculates ``(new_value - old_value) / abs(old_value) * 100`` to retain
    the PA4 tool's behavior for positive and negative baselines. The result is
    expressed in percentage points: ``8.0`` means an 8% increase and ``-8.0``
    means an 8% decrease. Inputs must use the same unit and scale.

    Args:
        old_value: Baseline value in any unit. It may be negative but not zero.
        new_value: New value in the same unit and scale as ``old_value``.

    Returns:
        Signed percentage change, where positive values indicate an increase
        and negative values indicate a decrease.

    Raises:
        ValueError: If ``old_value`` is zero because percentage change is then
            undefined.
    """
    if old_value == 0:
        raise ValueError("percentage change is undefined when old_value is 0")
    return (new_value - old_value) / abs(old_value) * 100


def compare_values(a: float, b: float) -> str:
    """Compare two values and describe their absolute and percentage difference.

    Uses the PA4 comparison formula. The larger value is reported with the
    absolute difference and ``difference / abs(smaller) * 100``. Both inputs
    must use the same unit and scale. If the smaller value is zero, the
    percentage difference is reported as infinity; equal values are reported
    without a percentage.

    Args:
        a: First value in any unit.
        b: Second value in the same unit and scale as ``a``.

    Returns:
        A deterministic sentence identifying equality or the larger input,
        absolute difference, and percentage difference.
    """
    if a == b:
        return f"{a:g} and {b:g} are equal"
    larger, smaller = (a, b) if a > b else (b, a)
    difference = larger - smaller
    percentage = (
        difference / abs(smaller) * 100 if smaller != 0 else float("inf")
    )
    label = "a" if a > b else "b"
    return (
        f"{larger:g} ({label}) is larger by {difference:g} "
        f"({percentage:.2f}% greater than {smaller:g})"
    )


REGISTERED_FUNCTIONS: tuple[Callable[..., float | str], ...] = (
    growth_rate,
    percentage_change,
    compare_values,
)


class FunctionClient(Protocol):
    """Minimal client surface needed for registration and direct execution."""

    def create_function(self, *, sql_function_body: str) -> object:
        """Create or replace a SQL Unity Catalog function."""

    def create_python_function(
        self,
        *,
        func: Callable[..., object],
        catalog: str,
        schema: str,
        replace: bool,
    ) -> object:
        """Create or replace a Python Unity Catalog function."""

    def execute_function(self, function_name: str, parameters: dict[str, object]) -> object:
        """Execute a Unity Catalog function with named parameters."""


def create_client() -> FunctionClient:
    """Create a Databricks function client only for an explicit cloud operation."""
    from unitycatalog.ai.core.databricks import DatabricksFunctionClient

    return DatabricksFunctionClient()


def function_names(catalog: str, schema: str) -> list[str]:
    """Return fully qualified names for all selected PA4 functions."""
    _validate_namespace(catalog, schema)
    return [f"{catalog}.{schema}.{func.__name__}" for func in REGISTERED_FUNCTIONS]


SQL_FUNCTION_LEAF = "to_billions"


def sql_function_name(catalog: str, schema: str) -> str:
    """Return the fully qualified Task 1.2 SQL function name."""
    _validate_namespace(catalog, schema)
    return f"{catalog}.{schema}.{SQL_FUNCTION_LEAF}"


def load_sql_function(sql_path: Path | None = None) -> str:
    """Load the checked-in Task 1.2 SQL function definition.

    Args:
        sql_path: Optional SQL file override, primarily for local testing.

    Returns:
        Complete ``CREATE OR REPLACE FUNCTION`` statement.

    Raises:
        ValueError: If the SQL file is empty.
    """
    path = sql_path or Path(__file__).with_name("functions.sql")
    sql_body = path.read_text(encoding="utf-8").strip()
    if not sql_body:
        raise ValueError(f"SQL function definition is empty: {path}")
    return sql_body


def register_sql_function(
    catalog: str,
    schema: str,
    *,
    client: FunctionClient | None = None,
    sql_path: Path | None = None,
) -> str:
    """Register the checked-in SQL-defined Unity Catalog function.

    Args:
        catalog: Existing Unity Catalog catalog name.
        schema: Existing schema name within ``catalog``.
        client: Optional pre-created function client. When omitted, a client is
            created lazily for this explicit registration operation.
        sql_path: Optional SQL file override, primarily for local testing.

    Returns:
        Fully qualified name of the registered SQL function.

    Raises:
        ValueError: If the configured namespace does not match the checked-in DDL.
        RuntimeError: If Unity Catalog registration fails.
    """
    qualified_name = sql_function_name(catalog, schema)
    sql_body = load_sql_function(sql_path)
    normalized_sql = " ".join(sql_body.replace("`", "").split()).lower()
    expected_declaration = f"function {qualified_name}(".lower()
    if expected_declaration not in normalized_sql:
        raise ValueError(
            "SQL function namespace does not match configuration: "
            f"expected {qualified_name}"
        )

    active_client = client or create_client()
    print(f"Registering SQL function {qualified_name} ...")
    try:
        active_client.create_function(sql_function_body=sql_body)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to register SQL function {qualified_name}: {exc}"
        ) from exc
    print(f"Registered SQL function {qualified_name}")
    return qualified_name


def verify_sql_function(
    client: FunctionClient,
    function_name: str,
) -> dict[str, object]:
    """Directly execute and validate the Task 1.2 SQL function.

    Uses Meridian FY2023 net revenue of 16.91 trillion raw yen. Dividing
    ``16_910_000_000_000`` yen by ``1e9`` must return ``16_910`` billion yen.

    Args:
        client: Authenticated Unity Catalog function client.
        function_name: Fully qualified ``to_billions`` function name.

    Returns:
        Verification record with the name, named input, expected value, actual
        value, and pass/fail status.

    Raises:
        ValueError: If ``function_name`` is not a fully qualified ``to_billions`` name.
        RuntimeError: If direct execution fails or returns an incorrect result.
    """
    if len(function_name.split(".")) != 3 or not function_name.endswith(
        f".{SQL_FUNCTION_LEAF}"
    ):
        raise ValueError(
            "function_name must be catalog.schema.to_billions"
        )

    inputs: dict[str, object] = {"amount_yen": 16_910_000_000_000.0}
    expected = float(inputs["amount_yen"]) / 1e9
    try:
        response = client.execute_function(function_name, inputs)
    except Exception as exc:
        raise RuntimeError(f"Failed to execute {function_name}: {exc}") from exc
    actual = _execution_value(response)
    passed = _values_match(expected, actual)
    record = {
        "function_name": function_name,
        "inputs": inputs,
        "expected": expected,
        "actual": actual,
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(
            f"Direct verification failed for {function_name}: "
            f"expected={expected}, actual={actual}"
        )
    return record


def register_functions(
    catalog: str,
    schema: str,
    replace: bool = True,
    *,
    client: FunctionClient | None = None,
) -> list[str]:
    """Register the selected PA4 functions in a Unity Catalog schema.

    Args:
        catalog: Existing Unity Catalog catalog name.
        schema: Existing schema name within ``catalog``.
        replace: Whether existing functions with the same names may be replaced.
        client: Optional pre-created function client. When omitted, a client is
            created lazily for this explicit registration operation.

    Returns:
        Fully qualified names of all successfully registered functions.

    Raises:
        ValueError: If ``catalog`` or ``schema`` is empty.
        RuntimeError: If any function cannot be registered.
    """
    names = function_names(catalog, schema)
    active_client = client or create_client()

    for func, qualified_name in zip(REGISTERED_FUNCTIONS, names, strict=True):
        print(f"Registering {qualified_name} ...")
        try:
            active_client.create_python_function(
                func=func,
                catalog=catalog,
                schema=schema,
                replace=replace,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to register {qualified_name}: {exc}") from exc
        print(f"Registered {qualified_name}")
    return names


def verify_functions(
    client: FunctionClient,
    function_names: list[str],
) -> list[dict[str, object]]:
    """Directly execute and validate every registered Python function.

    Args:
        client: Authenticated Unity Catalog function client.
        function_names: Fully qualified names returned by ``register_functions``.

    Returns:
        Verification records containing each name, named inputs, expected value,
        actual value, and pass/fail status.

    Raises:
        ValueError: If the supplied names do not contain each selected function.
        RuntimeError: If direct execution fails or any result is incorrect.
    """
    names_by_leaf = {name.rsplit(".", 1)[-1]: name for name in function_names}
    missing = [func.__name__ for func in REGISTERED_FUNCTIONS if func.__name__ not in names_by_leaf]
    if missing:
        raise ValueError(f"Missing function name(s) for verification: {', '.join(missing)}")

    cases: tuple[tuple[str, dict[str, object], object], ...] = (
        (
            "growth_rate",
            {"start_value": 16.91, "rate": 0.08, "years": 3.0},
            growth_rate(16.91, 0.08, 3.0),
        ),
        (
            "percentage_change",
            {"old_value": 14_550.0, "new_value": 16_910.0},
            percentage_change(14_550.0, 16_910.0),
        ),
        (
            "compare_values",
            {"a": 1_124.0, "b": 905.0},
            compare_values(1_124.0, 905.0),
        ),
    )

    records: list[dict[str, object]] = []
    failures: list[str] = []
    for leaf_name, inputs, expected in cases:
        qualified_name = names_by_leaf[leaf_name]
        try:
            response = client.execute_function(qualified_name, inputs)
        except Exception as exc:
            raise RuntimeError(f"Failed to execute {qualified_name}: {exc}") from exc
        actual = _execution_value(response)
        passed = _values_match(expected, actual)
        records.append(
            {
                "function_name": qualified_name,
                "inputs": inputs,
                "expected": expected,
                "actual": actual,
                "passed": passed,
            }
        )
        if not passed:
            failures.append(qualified_name)

    if failures:
        raise RuntimeError(
            "Direct verification failed for: " + ", ".join(failures)
        )
    return records


def _validate_namespace(catalog: str, schema: str) -> None:
    if not catalog or not catalog.strip():
        raise ValueError("catalog must be a non-empty string")
    if not schema or not schema.strip():
        raise ValueError("schema must be a non-empty string")


def _execution_value(response: object) -> object:
    error = getattr(response, "error", None)
    if error:
        raise RuntimeError(f"Unity Catalog function execution returned an error: {error}")
    value = getattr(response, "value", response)
    if isinstance(value, dict) and "value" in value:
        value = value["value"]
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _values_match(expected: object, actual: object) -> bool:
    if isinstance(expected, float) and isinstance(actual, (int, float)):
        return math.isclose(expected, float(actual), rel_tol=1e-9, abs_tol=1e-9)
    return expected == actual


def _load_assignment_config() -> ModuleType:
    config_path = Path(__file__).resolve().parents[1] / "config.py"
    spec = importlib.util.spec_from_file_location("extra_credit_config", config_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load assignment configuration: {config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _print_verification(records: Sequence[dict[str, object]]) -> None:
    print("Verification summary:")
    for record in records:
        status = "PASS" if record["passed"] else "FAIL"
        print(
            f"- {status} {record['function_name']}: "
            f"inputs={record['inputs']}, expected={record['expected']}, "
            f"actual={record['actual']}"
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Register and directly verify PA4 tools as Unity Catalog functions."
    )
    parser.add_argument(
        "--register",
        action="store_true",
        help="create or replace the selected Python functions",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="directly execute and validate every selected function",
    )
    parser.add_argument(
        "--no-replace",
        action="store_true",
        help="do not replace existing functions during registration",
    )
    parser.add_argument(
        "--register-sql",
        action="store_true",
        help="create or replace the SQL-defined to_billions function",
    )
    parser.add_argument(
        "--verify-sql",
        action="store_true",
        help="directly execute and validate the SQL-defined function",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run explicitly requested registration and verification operations."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not any((args.register, args.verify, args.register_sql, args.verify_sql)):
        parser.error(
            "at least one registration or verification option is required"
        )

    try:
        config = _load_assignment_config()
        config.validate_config(["catalog", "schema"])
        catalog = config.SETTINGS["catalog"]
        schema = config.SETTINGS["schema"]
        names = function_names(catalog, schema)
        client = create_client()

        if args.register:
            names = register_functions(
                catalog,
                schema,
                replace=not args.no_replace,
                client=client,
            )
        if args.verify:
            _print_verification(verify_functions(client, names))
        sql_name = sql_function_name(catalog, schema)
        if args.register_sql:
            sql_name = register_sql_function(
                catalog,
                schema,
                client=client,
            )
        if args.verify_sql:
            _print_verification([verify_sql_function(client, sql_name)])
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("Unity Catalog function operation completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
