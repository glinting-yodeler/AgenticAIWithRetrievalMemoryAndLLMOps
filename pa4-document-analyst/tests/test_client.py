"""Offline tests for the Part 3 Document Analyst client."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import requests

from client.sdk import AnalystClientError, DocumentAnalystClient


def make_response(
    status: int = 200,
    payload=None,
    *,
    headers: dict[str, str] | None = None,
) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.headers.update(headers or {"Content-Type": "application/json"})
    response._content = requests.models.complexjson.dumps(payload).encode()
    response.reason = "test response"
    return response


def make_client(**kwargs) -> DocumentAnalystClient:
    return DocumentAnalystClient(
        "test-endpoint",
        host="https://example.databricks.com",
        token="test-token",
        **kwargs,
    )


def test_ask_parses_raw_langgraph_state() -> None:
    client = make_client()
    client._session.request = Mock(
        return_value=make_response(
            payload=[
                {
                    "messages": [{"role": "ai", "content": "cited answer"}],
                    "final_answer": "cited answer",
                }
            ]
        )
    )

    assert client.ask("What was net income?") == "cited answer"


def test_health_check_requires_ready_state() -> None:
    client = make_client()
    client._session.request = Mock(
        side_effect=[
            make_response(payload={"state": {"ready": "READY"}}),
            make_response(payload={"state": {"ready": "NOT_READY"}}),
        ]
    )

    assert client.health_check() is True
    assert client.health_check() is False


def test_retries_503_with_exponential_backoff(monkeypatch) -> None:
    client = make_client(max_retries=2)
    client._session.request = Mock(
        side_effect=[
            make_response(status=503, payload={"message": "scaling"}),
            make_response(status=503, payload={"message": "still scaling"}),
            make_response(payload=[{"final_answer": "ready now"}]),
        ]
    )
    sleeps: list[float] = []
    monkeypatch.setattr("client.sdk.time.sleep", sleeps.append)

    assert client.ask("Try the endpoint") == "ready now"
    assert client._session.request.call_count == 3
    assert sleeps == [1, 2]


def test_timeout_reports_endpoint_and_elapsed_time() -> None:
    client = make_client(timeout=0.001)
    client._session.request = Mock(side_effect=requests.Timeout("read timed out"))

    with pytest.raises(TimeoutError, match="test-endpoint.*timed out after"):
        client.ask("This will time out")


def test_http_error_exposes_status_message_and_request_id() -> None:
    client = make_client(max_retries=0)
    client._session.request = Mock(
        return_value=make_response(
            status=401,
            payload={"message": "unauthorized"},
            headers={
                "Content-Type": "application/json",
                "x-request-id": "request-123",
            },
        )
    )

    with pytest.raises(AnalystClientError) as raised:
        client.ask("Question")
    assert raised.value.status_code == 401
    assert raised.value.request_id == "request-123"
    assert "unauthorized" in str(raised.value)


def test_streaming_parses_sse_deltas() -> None:
    client = make_client()
    response = requests.Response()
    response.status_code = 200
    response.headers["Content-Type"] = "text/event-stream"
    response._content = (
        b'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
        b"data: [DONE]\n\n"
    )
    response._content_consumed = True
    client._session.request = Mock(return_value=response)

    assert list(client.ask_streaming("Stream it")) == ["hello ", "world"]


def test_streaming_accepts_single_json_completion() -> None:
    client = make_client()
    client._session.request = Mock(
        return_value=make_response(payload=[{"final_answer": "one complete chunk"}])
    )

    assert list(client.ask_streaming("Fallback")) == ["one complete chunk"]
