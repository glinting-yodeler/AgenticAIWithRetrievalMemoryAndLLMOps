"""Serve the GIVEN PA4 MCP tools as a standalone Databricks App."""

from __future__ import annotations

import os

from tools.mcp_server import mcp

DEFAULT_APP_PORT = 8000
MCP_API_PATH = "/api/mcp"


def configure_server() -> None:
    """Configure FastMCP for the Databricks Apps reverse proxy."""
    raw_port = os.environ.get("DATABRICKS_APP_PORT", str(DEFAULT_APP_PORT))
    try:
        port = int(raw_port)
    except ValueError as exc:
        raise ValueError("DATABRICKS_APP_PORT must be an integer") from exc
    if not 1 <= port <= 65535:
        raise ValueError("DATABRICKS_APP_PORT must be between 1 and 65535")

    mcp.settings.host = "0.0.0.0"
    mcp.settings.port = port
    # Databricks Apps accepts programmatic OAuth bearer traffic on /api routes.
    mcp.settings.streamable_http_path = MCP_API_PATH
    # The Databricks Apps proxy performs hostname validation and authentication.
    # FastMCP's localhost-only DNS-rebinding defaults would reject the app URL.
    mcp.settings.transport_security.enable_dns_rebinding_protection = False


def main() -> None:
    """Start the long-lived streamable-HTTP MCP service."""
    configure_server()
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
