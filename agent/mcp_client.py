"""Thin synchronous adapter for calling the local stdio MCP server."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from src.repository.clinical_repository import AccessDeniedError


async def _call_tool(patient_id: str, review_status: str | None, include_ecg: bool, include_diagnoses: bool) -> dict[str, Any]:
    params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"], env=os.environ.copy())
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool("get_patient_clinical_bundle", arguments={
                "patient_id": patient_id,
                "review_status": review_status,
                "include_ecg": include_ecg,
                "include_diagnoses": include_diagnoses,
            })
            if result.isError:
                detail = " ".join(getattr(item, "text", "") for item in result.content)
                raise RuntimeError(f"MCP clinical bundle tool failed: {detail}")
            structured = getattr(result, "structuredContent", None)
            if isinstance(structured, dict):
                return structured
            for item in result.content:
                raw = getattr(item, "text", None)
                if raw:
                    decoded = json.loads(raw)
                    if isinstance(decoded, dict):
                        return decoded
            raise RuntimeError("MCP tool returned no structured clinical bundle")


def get_patient_clinical_bundle(patient_id: str, review_status: str | None = None,
                                include_ecg: bool = True, include_diagnoses: bool = True) -> dict[str, Any]:
    """Call the configured local stdio MCP server and return its bundle."""
    return asyncio.run(_call_tool(patient_id, review_status, include_ecg, include_diagnoses))
