"""Smoke test for the exposed local MCP tool schema."""
import asyncio

import pytest

mcp_sdk = pytest.importorskip("mcp")
from mcp_server.server import mcp


def test_mcp_exposes_only_expected_bundle_tool_schema():
    tools = asyncio.run(mcp.list_tools())
    assert [tool.name for tool in tools] == ["get_patient_clinical_bundle"]
    schema = tools[0].inputSchema
    assert set(schema["properties"]) == {
        "patient_id", "review_status", "include_ecg", "include_diagnoses"
    }
    assert schema["required"] == ["patient_id"]
