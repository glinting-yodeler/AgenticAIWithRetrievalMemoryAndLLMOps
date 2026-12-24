"""Programmatic client for structured queries against the Meridian Genie Space.

The module is import-safe. A WorkspaceClient is created only when query_genie()
or the guarded command-line entry point is called.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from typing import Any

SUCCESS_STATUSES = {"COMPLETED", "SUCCEEDED"}
FAILURE_STATUSES = {"CANCELLED", "FAILED", "QUERY_RESULT_EXPIRED"}


@dataclass(frozen=True)
class GenieQueryResult:
    """Structured output returned by one Genie conversation turn."""

    question: str
    conversation_id: str
    message_id: str
    generated_sql: str
    columns: list[str]
    rows: list[dict[str, object]]
    status: str
    raw_response_summary: dict[str, object]


def _enum_value(value: Any) -> str:
    raw = getattr(value, "value", value)
    return str(raw or "").upper()


def _query_attachment(message: Any) -> tuple[str, Any | None]:
    for attachment in list(getattr(message, "attachments", None) or []):
        query = getattr(attachment, "query", None)
        if query is not None:
            return str(getattr(attachment, "attachment_id", "") or ""), query
    return "", None


def _statement_rows(statement_response: Any) -> tuple[list[str], list[dict[str, object]]]:
    manifest = getattr(statement_response, "manifest", None)
    schema = getattr(manifest, "schema", None)
    columns = [
        str(column.name)
        for column in list(getattr(schema, "columns", None) or [])
        if getattr(column, "name", None)
    ]
    result = getattr(statement_response, "result", None)
    values = list(getattr(result, "data_array", None) or [])
    rows = [dict(zip(columns, row, strict=False)) for row in values]
    return columns, rows


def parse_genie_response(
    question: str,
    message: Any,
    query_result_response: Any | None = None,
) -> GenieQueryResult:
    """Parse SDK message and statement objects without making a cloud call."""

    status = _enum_value(getattr(message, "status", None))
    if status in FAILURE_STATUSES:
        error = getattr(message, "error", None)
        raise RuntimeError(f"Genie query failed with status {status}: {error}")
    attachment_id, query_attachment = _query_attachment(message)
    generated_sql = str(getattr(query_attachment, "query", "") or "")
    columns: list[str] = []
    rows: list[dict[str, object]] = []
    if query_result_response is not None:
        statement = getattr(query_result_response, "statement_response", None)
        if statement is not None:
            columns, rows = _statement_rows(statement)
    return GenieQueryResult(
        question=question,
        conversation_id=str(getattr(message, "conversation_id", "") or ""),
        message_id=str(getattr(message, "message_id", None) or getattr(message, "id", "") or ""),
        generated_sql=generated_sql,
        columns=columns,
        rows=rows,
        status=status,
        raw_response_summary={
            "attachment_id": attachment_id,
            "attachment_count": len(list(getattr(message, "attachments", None) or [])),
            "has_query": query_attachment is not None,
            "row_count": len(rows),
        },
    )


def query_genie(
    question: str,
    space_id: str | None = None,
    *,
    workspace_client: Any | None = None,
    profile: str | None = None,
) -> GenieQueryResult:
    """Ask the configured Genie Space and return generated SQL plus tabular rows."""

    prompt = question.strip()
    if not prompt:
        raise ValueError("Genie question must not be empty")
    resolved_space_id = (space_id or os.getenv("EC_GENIE_SPACE_ID", "")).strip()
    if not resolved_space_id:
        raise ValueError("Missing required configuration: EC_GENIE_SPACE_ID")
    if workspace_client is None:
        from databricks.sdk import WorkspaceClient

        workspace_client = WorkspaceClient(
            profile=profile or os.getenv("DATABRICKS_CONFIG_PROFILE", "DEFAULT")
        )
    message = workspace_client.genie.start_conversation_and_wait(
        space_id=resolved_space_id,
        content=prompt,
    )
    attachment_id, query_attachment = _query_attachment(message)
    query_response = None
    if query_attachment is not None:
        conversation_id = str(getattr(message, "conversation_id", "") or "")
        message_id = str(getattr(message, "message_id", None) or getattr(message, "id", "") or "")
        if not conversation_id or not message_id:
            raise RuntimeError("Genie query response omitted conversation/message IDs")
        if attachment_id:
            query_response = workspace_client.genie.get_message_attachment_query_result(
                space_id=resolved_space_id,
                conversation_id=conversation_id,
                message_id=message_id,
                attachment_id=attachment_id,
            )
        else:
            query_response = workspace_client.genie.get_message_query_result(
                space_id=resolved_space_id,
                conversation_id=conversation_id,
                message_id=message_id,
            )
    parsed = parse_genie_response(prompt, message, query_response)
    if parsed.status and parsed.status not in SUCCESS_STATUSES:
        raise RuntimeError(f"Genie query ended in unexpected status: {parsed.status}")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="natural-language structured-data question")
    parser.add_argument("--space-id", help="override EC_GENIE_SPACE_ID")
    args = parser.parse_args()
    result = query_genie(args.question, args.space_id)
    print(json.dumps(asdict(result), indent=2, ensure_ascii=False))
    print(
        "Genie returns structured tabular results, not the final polished "
        "narrative answer. The agent synthesizer must verbalize these results."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Genie query failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
