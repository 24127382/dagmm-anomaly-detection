"""Local stdio MCP server exposing the authenticated clinical bundle tool."""
from __future__ import annotations

import logging
import os
import sys
from typing import Any

from mcp.server.fastmcp import FastMCP
from supabase import create_client

from src.repository.clinical_repository import ClinicalRepository

logging.basicConfig(stream=sys.stderr, level=logging.INFO)
logger = logging.getLogger("anomaly_detection.mcp")
mcp = FastMCP("anomaly-detection-clinical")


def _repository() -> ClinicalRepository:
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise RuntimeError("MCP server requires SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY")
    return ClinicalRepository(create_client(url, key))


@mcp.tool()
def get_patient_clinical_bundle(
    patient_id: str,
    review_status: str | None = None,
    include_ecg: bool = True,
    include_diagnoses: bool = True,
) -> dict[str, Any]:
    """Return clinical data for the doctor configured on this local server."""
    doctor_id = os.getenv("MCP_DOCTOR_ID")
    if not doctor_id:
        raise RuntimeError("MCP_DOCTOR_ID must be set in the MCP server environment")
    logger.info("Loading clinical bundle for configured doctor and requested patient")
    return _repository().load_patient_bundle_for_doctor(
        doctor_id=doctor_id,
        patient_id=patient_id,
        review_status=review_status,
        include_ecg=include_ecg,
        include_diagnoses=include_diagnoses,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
