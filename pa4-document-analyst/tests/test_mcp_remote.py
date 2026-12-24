"""Offline contract tests for the Bonus C remote MCP transport."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import agent.graph as graph_module
from agent.graph import _remote_mcp_connection
from deployment.mcp_app.app import configure_server, mcp


def test_remote_connection_uses_streamable_http_and_bearer_token():
    connection = _remote_mcp_connection(
        "https://mcp-tools.example.databricksapps.com/",
        token="test-token",
    )

    assert connection == {
        "url": "https://mcp-tools.example.databricksapps.com/mcp",
        "transport": "streamable_http",
        "headers": {"Authorization": "Bearer test-token"},
        "timeout": 30.0,
        "sse_read_timeout": 30.0,
    }


def test_remote_connection_does_not_duplicate_mcp_path():
    connection = _remote_mcp_connection(
        "https://mcp-tools.example.databricksapps.com/mcp",
        token="test-token",
    )

    assert connection["url"].endswith("/mcp")
    assert not connection["url"].endswith("/mcp/mcp")


def test_remote_connection_timeout_is_configurable(monkeypatch):
    monkeypatch.setenv("MCP_REQUEST_TIMEOUT", "12.5")

    connection = _remote_mcp_connection(
        "https://mcp-tools.example.databricksapps.com",
        token="test-token",
    )

    assert connection["timeout"] == 12.5
    assert connection["sse_read_timeout"] == 12.5


def test_configured_url_uses_remote_client_without_stdio(monkeypatch):
    captured = {}

    class FakeClient:
        def __init__(self, connections):
            captured.update(connections)

        async def get_tools(self):
            return [SimpleNamespace(name="calculate")]

    def fail_if_stdio_is_configured():
        raise AssertionError("stdio setup must not run when MCP_SERVER_URL is set")

    monkeypatch.setenv("MCP_SERVER_URL", "https://mcp-tools.example.databricksapps.com")
    monkeypatch.setenv("MCP_SERVER_TOKEN", "test-token")
    monkeypatch.setattr(
        "langchain_mcp_adapters.client.MultiServerMCPClient",
        FakeClient,
    )
    monkeypatch.setattr(
        graph_module,
        "_ensure_mcp_subprocess_errlog",
        fail_if_stdio_is_configured,
    )

    tools = graph_module.load_mcp_tools()

    assert [tool.name for tool in tools] == ["calculate"]
    assert captured["analyst"]["transport"] == "streamable_http"
    assert captured["analyst"]["url"].endswith("/mcp")


def test_databricks_app_server_uses_runtime_port(monkeypatch):
    monkeypatch.setenv("DATABRICKS_APP_PORT", "8123")
    configure_server()

    assert mcp.settings.host == "0.0.0.0"
    assert mcp.settings.port == 8123
    assert mcp.settings.streamable_http_path == "/api/mcp"
    assert not mcp.settings.transport_security.enable_dns_rebinding_protection


def test_databricks_app_rejects_invalid_port(monkeypatch):
    monkeypatch.setenv("DATABRICKS_APP_PORT", "invalid")

    with pytest.raises(ValueError, match="must be an integer"):
        configure_server()


def test_app_yaml_runs_the_required_entrypoint():
    app_yaml = Path("deployment/mcp_app/app.yaml").read_text(encoding="utf-8")

    assert '"python"' in app_yaml
    assert '"deployment/mcp_app/app.py"' in app_yaml
