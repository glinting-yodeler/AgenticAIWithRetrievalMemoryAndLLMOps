"""Local tests for the pure PA4-derived Unity Catalog function bodies."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

MODULE_PATH = Path(__file__).with_name("register_functions.py")
SPEC = importlib.util.spec_from_file_location("ec_register_functions", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
FUNCTIONS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FUNCTIONS)


def test_growth_rate_meridian_example() -> None:
    expected = 16.91 * (1 + 0.08) ** 3
    assert FUNCTIONS.growth_rate(16.91, 0.08, 3.0) == pytest.approx(expected)


def test_growth_rate_zero_rate_and_zero_years() -> None:
    assert FUNCTIONS.growth_rate(16.91, 0.0, 3.0) == pytest.approx(16.91)
    assert FUNCTIONS.growth_rate(16.91, 0.08, 0.0) == pytest.approx(16.91)


def test_growth_rate_rejects_non_real_domain() -> None:
    with pytest.raises(ValueError, match="real-valued"):
        FUNCTIONS.growth_rate(100.0, -1.5, 0.5)


def test_percentage_change_standard_and_negative_change() -> None:
    assert FUNCTIONS.percentage_change(100.0, 125.0) == pytest.approx(25.0)
    assert FUNCTIONS.percentage_change(100.0, 90.0) == pytest.approx(-10.0)


def test_percentage_change_uses_absolute_negative_baseline() -> None:
    assert FUNCTIONS.percentage_change(-100.0, -80.0) == pytest.approx(20.0)


def test_percentage_change_rejects_zero_baseline() -> None:
    with pytest.raises(ValueError, match="undefined"):
        FUNCTIONS.percentage_change(0.0, 10.0)


def test_compare_values_standard_equality_and_zero() -> None:
    assert FUNCTIONS.compare_values(12.0, 10.0) == (
        "12 (a) is larger by 2 (20.00% greater than 10)"
    )
    assert FUNCTIONS.compare_values(7.0, 7.0) == "7 and 7 are equal"
    assert FUNCTIONS.compare_values(5.0, 0.0) == (
        f"5 (a) is larger by 5 ({math.inf:.2f}% greater than 0)"
    )


def test_sql_definition_matches_confirmed_namespace() -> None:
    sql = FUNCTIONS.load_sql_function()
    assert "CREATE OR REPLACE FUNCTION cs4603.default.to_billions" in sql
    assert "RETURN amount_yen / 1e9;" in sql


def test_sql_registration_and_direct_verification_are_explicit() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.sql_body = ""

        def create_function(self, *, sql_function_body: str) -> object:
            self.sql_body = sql_function_body
            return object()

        def execute_function(
            self, function_name: str, parameters: dict[str, object]
        ) -> object:
            assert function_name == "cs4603.default.to_billions"
            return SimpleNamespace(value=float(parameters["amount_yen"]) / 1e9)

    client = FakeClient()
    name = FUNCTIONS.register_sql_function("cs4603", "default", client=client)
    record = FUNCTIONS.verify_sql_function(client, name)
    assert name == "cs4603.default.to_billions"
    assert "CREATE OR REPLACE FUNCTION" in client.sql_body
    assert record["actual"] == pytest.approx(16_910.0)
    assert record["passed"] is True
