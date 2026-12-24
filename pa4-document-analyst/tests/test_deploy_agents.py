"""Offline contract tests for the Bonus B databricks-agents deployment."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from deployment.deploy_agents import (
    BonusBConfig,
    _normalize_mcp_server_url,
    _qualified_name,
    deploy_registered_agent,
    model_resources,
)


def config() -> BonusBConfig:
    return BonusBConfig(
        host="https://example.databricks.com",
        catalog="workspace",
        schema="default",
        model_name="workspace.default.test_document_analyst_agents",
        endpoint_name="test-document-analyst-agents",
        experiment_name="/Users/test@example.com/pa4-agents",
        llm_endpoint="databricks-test-llm",
        embeddings_endpoint="databricks-test-embeddings",
        vector_endpoint="test-vs-endpoint",
        vector_index="workspace.default.test_index",
    )


def test_qualified_agent_model_name() -> None:
    assert (
        _qualified_name("agent", "workspace", "default")
        == "workspace.default.agent"
    )
    assert (
        _qualified_name("workspace.default.agent", "ignored", "ignored")
        == "workspace.default.agent"
    )
    with pytest.raises(ValueError):
        _qualified_name("invalid.two-level", "workspace", "default")


def test_databricks_app_url_uses_authenticated_api_base() -> None:
    assert _normalize_mcp_server_url(
        "https://mcp-tools.example.databricksapps.com/"
    ) == "https://mcp-tools.example.databricksapps.com/api"
    assert _normalize_mcp_server_url(
        "https://mcp-tools.example.databricksapps.com/api"
    ) == "https://mcp-tools.example.databricksapps.com/api"


def test_resources_and_runtime_environment_enable_automatic_auth() -> None:
    candidate = config()
    assert [resource.name for resource in model_resources(candidate)] == [
        "databricks-test-llm",
        "workspace.default.test_index",
    ]
    assert candidate.runtime_environment == {
        "DATABRICKS_MODEL": "databricks-test-llm",
        "EMBEDDINGS_ENDPOINT": "databricks-test-embeddings",
        "VECTOR_SEARCH_ENDPOINT": "test-vs-endpoint",
        "VECTOR_SEARCH_INDEX": "workspace.default.test_index",
    }
    assert "DATABRICKS_TOKEN" not in candidate.runtime_environment
    assert "DATABRICKS_HOST" not in candidate.runtime_environment


def test_remote_mcp_app_is_declared_for_automatic_authentication() -> None:
    candidate = replace(
        config(),
        mcp_server_url="https://mcp-tools.example.databricksapps.com",
        mcp_app_name="cs4603-mcp-tools",
    )

    resources = model_resources(candidate)

    assert candidate.runtime_environment["MCP_SERVER_URL"] == candidate.mcp_server_url
    assert candidate.runtime_environment["MCP_DATABRICKS_HOST"] == candidate.host
    assert "MCP_SERVER_TOKEN" not in candidate.runtime_environment
    assert "DATABRICKS_HOST" not in candidate.runtime_environment
    assert "DATABRICKS_TOKEN" not in candidate.runtime_environment
    assert any(
        type(resource).__name__ == "DatabricksApp"
        and resource.name == "cs4603-mcp-tools"
        for resource in resources
    )


def test_remote_mcp_can_use_a_secret_backed_oauth_token() -> None:
    candidate = replace(
        config(),
        mcp_server_url="https://mcp-tools.example.databricksapps.com/api",
        mcp_app_name="cs4603-mcp-tools",
        mcp_token_secret_key="MCP_SERVER_OAUTH",
    )

    assert candidate.runtime_environment["MCP_SERVER_TOKEN"] == (
        "{{secrets/cs4603-deploy/MCP_SERVER_OAUTH}}"
    )
    assert "MCP_DATABRICKS_HOST" not in candidate.runtime_environment
    assert "DATABRICKS_HOST" not in candidate.runtime_environment
    assert "DATABRICKS_TOKEN" not in candidate.runtime_environment


def test_agents_deploy_contract() -> None:
    calls = []

    def fake_deploy(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            endpoint_name="test-document-analyst-agents",
            endpoint_url="https://example.databricks.com/endpoint",
            review_app_url="https://example.databricks.com/review",
        )

    deployment = deploy_registered_agent(
        config(),
        "8",
        deploy_fn=fake_deploy,
        wait_for_ready=False,
    )

    assert deployment.review_app_url.endswith("/review")
    assert calls == [
        {
            "model_name": "workspace.default.test_document_analyst_agents",
            "model_version": 8,
            "scale_to_zero": True,
            "workload_size": "Small",
            "endpoint_name": "test-document-analyst-agents",
            "environment_vars": config().runtime_environment,
            "deploy_feedback_model": False,
            "description": (
                "CS4603 PA4 Document Analyst — Bonus B Agent Framework deployment"
            ),
        }
    ]


def test_agents_deploy_reuses_identical_existing_version() -> None:
    existing = SimpleNamespace(
        endpoint_name="test-document-analyst-agents",
        endpoint_url="https://example.databricks.com/endpoint",
        review_app_url="https://example.databricks.com/review",
    )

    def duplicate_deploy(**kwargs):
        raise ValueError(
            "Endpoint test-document-analyst-agents already serves model "
            "workspace.default.test_document_analyst_agents, version 8."
        )

    deployment = deploy_registered_agent(
        config(),
        "8",
        deploy_fn=duplicate_deploy,
        get_deployments_fn=lambda model, version: [existing],
        wait_for_ready=False,
    )

    assert deployment is existing
