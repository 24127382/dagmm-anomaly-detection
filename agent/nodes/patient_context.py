from __future__ import annotations

import os

from typing import Any

from agent.llm_provider import LLMProvider, LLMProviderError
from agent.state import AgentState, PatientData
from src.repository.clinical_repository import AccessDeniedError, ClinicalRepository

def make_query_db_node(repo: ClinicalRepository) -> Any:
    def query_db_node(state: AgentState) -> AgentState:
        doctor_id = state.get("doctor_id")
        patient_id = state.get("patient_id")

        if not patient_id and doctor_id:
            return {
                "intent": "clarify",
                "reply": "Vui lòng cung cấp rõ mã hoặc tên bệnh nhân bạn muốn kiểm tra.",
            }
        if not doctor_id:
            return {
                "intent": "blocked",
                "is_blocked": True,
                "reply": "Cần xác thực phiên bác sĩ trước khi truy vấn dữ liệu.",
            }
        if not patient_id:
            return {
                "intent": "clarify",
                "reply": "Vui lòng cung cấp rõ mã hoặc tên bệnh nhân bạn muốn kiểm tra.",
            }

        try:
            if os.getenv("USE_MCP_QUERY_DB", "false").strip().lower() in {"1", "true", "yes", "on"}:
                from agent.mcp_client import get_patient_clinical_bundle
                bundle = get_patient_clinical_bundle(patient_id=patient_id)
            else:
                bundle = repo.load_patient_bundle_for_doctor(doctor_id=doctor_id, patient_id=patient_id)
            patient = bundle["patient"]
            records = bundle["ecg_records"]
            diagnoses = bundle["diagnoses"]
        except (AccessDeniedError, RuntimeError):
            return {
                "intent": "blocked",
                "is_blocked": True,
                "block_reason": "Patient access denied.",
                "reply": "Bạn không có quyền truy cập hồ sơ bệnh nhân này.",
            }

        missing_fields: list[str] = []
        if not patient.get("clinical_context"):
            missing_fields.append("clinical_context")
        if not records:
            missing_fields.append("ecg_records")

        pdata = PatientData(
            patient_id=str(patient.get("id")),
            display_name=patient.get("display_name"),
            clinical_context=patient.get("clinical_context") or {},
            ecg_records=records,
            diagnoses=diagnoses,
            missing_fields=missing_fields,
        )
        sources = [f"patient:{pdata.patient_id}"] + [
            f"ecg_record:{r.get('id')}" for r in records if r.get("id")
        ]
        return {"patient_data": pdata, "sources": sources}

    return query_db_node


def make_patient_reply_node(llm: LLMProvider) -> Any:
    def patient_reply_node(state: AgentState) -> AgentState:
        msg = state.get("user_message", "")
        pdata = state.get("patient_data")
        sources = state.get("sources", [])

        system_prompt = (
            "Chỉ trả lời dựa trên dữ liệu bệnh nhân được cung cấp. "
            "Không tự suy diễn chẩn đoán hay bịa tiền sử/thuốc/tuổi nếu thiếu. "
            "Nêu rõ thông tin còn thiếu và đính kèm nguồn tham chiếu."
        )
        prompt = (
            f"Câu hỏi: {msg}\n"
            f"Dữ liệu bệnh nhân: {pdata}\n"
            f"Nguồn: {sources}"
        )
        try:
            reply = llm.generate(prompt, system_prompt=system_prompt)
        except LLMProviderError as exc:
            return {
                "reply": "Hiện không thể tạo phản hồi từ dịch vụ ngôn ngữ. Vui lòng thử lại sau.",
                "llm_error": str(exc),
            }
        return {"reply": reply}

    return patient_reply_node
