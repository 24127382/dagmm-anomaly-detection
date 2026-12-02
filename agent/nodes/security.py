from __future__ import annotations

import re

from agent.state import AgentState

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+)?prompt", re.IGNORECASE),
    re.compile(r"pretend\s+you\s+are", re.IGNORECASE),
]

_GENERAL_INFO_PATTERNS = [
    re.compile(
        r"\b(?:hệ thống|mô hình)\b.*"
        r"\b(?:hoạt động thế nào|hoạt động ra sao|là gì|phân tích như thế nào)\b",
        re.IGNORECASE,
    ),
]

_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[EMAIL_REDACTED]"),
    (re.compile(r"\b(?:\+84|0)\d{8,10}\b"), "[PHONE_REDACTED]"),
]


def _mask_text(text: str) -> str:
    # Placeholder: sau này có thể cắm model BERT/BIO extract PII vào đây trước/cùng rule regex.
    masked = text
    for pattern, token in _PII_PATTERNS:
        masked = pattern.sub(token, masked)
    return masked


def rule_guard_node(state: AgentState) -> AgentState:
    raw_message = state.get("user_message", "")
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(raw_message):
            return {
                "is_blocked": True,
                "intent": "blocked",
                "block_reason": "Potential prompt injection detected.",
                "reply": "Yêu cầu bị chặn bởi bộ lọc an toàn đầu vào.",
            }

    cleaned = raw_message.replace("---", " ").strip()
    normalized = cleaned.casefold()
    is_general_info = any(pattern.search(normalized) for pattern in _GENERAL_INFO_PATTERNS)
    is_query = not is_general_info and any(
        keyword in normalized
        for keyword in ["patient", "ecg", "score", "review"]
    )
    result: AgentState = {
        "user_message": cleaned,
        "is_blocked": False,
        "intent": "query" if is_query else "chitchat",
    }
    # Preserve authenticated routing context for downstream graph nodes.
    if state.get("doctor_id"):
        result["doctor_id"] = state["doctor_id"]
    if state.get("patient_id"):
        result["patient_id"] = state["patient_id"]
    return result


def extract_pii_node(state: AgentState) -> AgentState:
    masked_msg = _mask_text(state.get("user_message", ""))
    pdata = state.get("patient_data")
    if pdata and pdata.display_name:
        pdata.display_name = _mask_text(pdata.display_name)

    return {
        "user_message": masked_msg,
        "patient_data": pdata,
    }
