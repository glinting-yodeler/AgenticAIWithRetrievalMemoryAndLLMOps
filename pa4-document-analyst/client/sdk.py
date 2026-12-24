"""Python client SDK for the deployed Document Analyst (Part 3).

TODO: Implement `DocumentAnalystClient` and `AnalystClientError` per Task 3.1:
  - __init__(endpoint_name, host=None, token=None, timeout=120.0, max_retries=3):
    read DATABRICKS_HOST/DATABRICKS_TOKEN from env when not provided.
  - ask(question) -> str
  - ask_streaming(question) -> Iterator[str]   (yield chunks as they arrive)
  - health_check() -> bool                      (True only when endpoint READY)
  - exponential backoff on 429/503, TimeoutError with elapsed time, and wrap HTTP
    errors in AnalystClientError(status_code, message, request_id).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote

import requests


class AnalystClientError(Exception):
    def __init__(self, message: str, status_code=None, request_id=None):
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id


class DocumentAnalystClient:
    def __init__(
        self,
        endpoint_name: str,
        host: str | None = None,
        token: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        resolved_host = host or os.getenv("DATABRICKS_HOST")
        resolved_token = token or os.getenv("DATABRICKS_TOKEN")
        if not endpoint_name or not endpoint_name.strip():
            raise ValueError("endpoint_name must be a non-empty string")
        if not resolved_host:
            raise ValueError(
                "Databricks host is required; pass host or set DATABRICKS_HOST"
            )
        if not resolved_token:
            raise ValueError(
                "Databricks token is required; pass token or set DATABRICKS_TOKEN"
            )
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")

        self.endpoint_name = endpoint_name.strip()
        self.host = resolved_host.rstrip("/")
        self.token = resolved_token
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self._session = requests.Session()
        self._headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
        encoded_name = quote(self.endpoint_name, safe="")
        self._invocations_url = (
            f"{self.host}/serving-endpoints/{encoded_name}/invocations"
        )
        self._status_url = f"{self.host}/api/2.0/serving-endpoints/{encoded_name}"
        return
        raise NotImplementedError("Task 3.1: implement the client constructor")

    def ask(self, question: str) -> str:
        self._validate_question(question)
        response = self._request(
            "POST",
            self._invocations_url,
            json={"messages": [{"role": "user", "content": question}]},
        )
        try:
            payload = response.json()
        except (requests.JSONDecodeError, ValueError) as exc:
            raise AnalystClientError(
                "The serving endpoint returned invalid JSON",
                status_code=response.status_code,
                request_id=self._request_id(response),
            ) from exc
        return self._extract_answer(payload)
        raise NotImplementedError("Task 3.1: implement ask()")

    def ask_streaming(self, question: str) -> Iterator[str]:
        self._validate_question(question)
        started = time.perf_counter()
        headers = {**self._headers, "Accept": "text/event-stream"}
        response = self._request(
            "POST",
            self._invocations_url,
            headers=headers,
            json={"messages": [{"role": "user", "content": question}]},
            stream=True,
        )

        content_type = response.headers.get("Content-Type", "").lower()
        if "text/event-stream" not in content_type:
            try:
                yield self._extract_answer(response.json())
                return
            except requests.Timeout as exc:
                self._raise_timeout(started, exc)
            except (requests.JSONDecodeError, ValueError) as exc:
                raise AnalystClientError(
                    "The serving endpoint returned invalid streaming data",
                    status_code=response.status_code,
                    request_id=self._request_id(response),
                ) from exc

        yielded = False
        try:
            for line in response.iter_lines(decode_unicode=True):
                if isinstance(line, bytes):
                    line = line.decode(response.encoding or "utf-8")
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                try:
                    event = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise AnalystClientError(
                        "The endpoint emitted malformed SSE JSON",
                        status_code=response.status_code,
                        request_id=self._request_id(response),
                    ) from exc
                chunk = self._extract_stream_chunk(event)
                if chunk:
                    yielded = True
                    yield chunk
        except requests.Timeout as exc:
            self._raise_timeout(started, exc)
        except requests.RequestException as exc:
            raise AnalystClientError(
                f"Streaming request failed: {exc}",
                request_id=self._request_id(response),
            ) from exc

        if not yielded:
            raise AnalystClientError(
                "The streaming response contained no answer text",
                status_code=response.status_code,
                request_id=self._request_id(response),
            )
        return
        raise NotImplementedError("Task 3.1: implement ask_streaming()")

    def health_check(self) -> bool:
        try:
            response = self._request("GET", self._status_url)
            state = response.json().get("state", {})
            return str(state.get("ready", "")).upper() == "READY"
        except (AnalystClientError, TimeoutError, requests.RequestException, ValueError):
            return False
        raise NotImplementedError("Task 3.1: implement health_check()")

    def _request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        started = time.perf_counter()
        headers = kwargs.pop("headers", self._headers)
        for attempt in range(self.max_retries + 1):
            try:
                response = self._session.request(
                    method,
                    url,
                    headers=headers,
                    timeout=self.timeout,
                    **kwargs,
                )
            except requests.Timeout as exc:
                self._raise_timeout(started, exc)
            except requests.RequestException as exc:
                raise AnalystClientError(f"Request failed: {exc}") from exc

            if response.status_code in {429, 503} and attempt < self.max_retries:
                delay = self._retry_delay(response, attempt)
                time.sleep(delay)
                continue
            if response.status_code >= 400:
                raise self._http_error(response)
            return response

        raise AnalystClientError("Request failed after retry attempts")

    def _raise_timeout(self, started: float, exc: Exception) -> None:
        elapsed = time.perf_counter() - started
        raise TimeoutError(
            f"Request to endpoint {self.endpoint_name!r} timed out after "
            f"{elapsed:.3f} seconds (configured timeout: {self.timeout:g}s)"
        ) from exc

    @staticmethod
    def _validate_question(question: str) -> None:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")

    @staticmethod
    def _request_id(response: requests.Response) -> str | None:
        for name in ("x-request-id", "x-databricks-request-id", "traceparent"):
            value = response.headers.get(name)
            if value:
                return value
        return None

    @staticmethod
    def _retry_delay(response: requests.Response, attempt: int) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                pass
        return min(2**attempt, 30)

    def _http_error(self, response: requests.Response) -> AnalystClientError:
        request_id = self._request_id(response)
        try:
            payload = response.json()
        except (requests.JSONDecodeError, ValueError):
            payload = None

        if isinstance(payload, dict):
            message = (
                payload.get("message")
                or payload.get("error")
                or payload.get("error_code")
            )
        else:
            message = None
        message = str(message or response.text or response.reason or "HTTP error")
        details = f"HTTP {response.status_code}: {message}"
        if request_id:
            details += f" (request ID: {request_id})"
        return AnalystClientError(
            details,
            status_code=response.status_code,
            request_id=request_id,
        )

    @classmethod
    def _extract_answer(cls, payload: Any) -> str:
        if isinstance(payload, list):
            if not payload:
                raise AnalystClientError("The endpoint returned an empty response list")
            return cls._extract_answer(payload[0])

        if isinstance(payload, str) and payload.strip():
            return payload

        if not isinstance(payload, dict):
            raise AnalystClientError("The endpoint response has an unsupported shape")

        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            choice = choices[0]
            if isinstance(choice, dict):
                message = choice.get("message", {})
                if isinstance(message, dict) and message.get("content"):
                    return str(message["content"])
                delta = choice.get("delta", {})
                if isinstance(delta, dict) and delta.get("content"):
                    return str(delta["content"])

        for key in ("predictions", "outputs"):
            nested = payload.get(key)
            if nested:
                return cls._extract_answer(nested)

        final_answer = payload.get("final_answer")
        if isinstance(final_answer, str) and final_answer.strip():
            return final_answer

        messages = payload.get("messages")
        if isinstance(messages, list) and messages:
            last = messages[-1]
            if isinstance(last, dict) and last.get("content"):
                return str(last["content"])

        content = payload.get("content")
        if isinstance(content, str) and content.strip():
            return content
        raise AnalystClientError("The endpoint response contained no answer text")

    @classmethod
    def _extract_stream_chunk(cls, event: Any) -> str | None:
        if isinstance(event, dict):
            choices = event.get("choices")
            if isinstance(choices, list) and choices:
                choice = choices[0]
                if isinstance(choice, dict):
                    delta = choice.get("delta", {})
                    if isinstance(delta, dict) and delta.get("content"):
                        return str(delta["content"])
            for key in ("delta", "content", "text"):
                value = event.get(key)
                if isinstance(value, str) and value:
                    return value
        try:
            return cls._extract_answer(event)
        except AnalystClientError:
            return None
