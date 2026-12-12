from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict


RoleType = Literal["user", "assistant", "system"]
IntentType = Literal["chitchat", "query", "blocked", "clarify"]


@dataclass
class Message:
    role: RoleType
    content: str
    timestamp: str | None = None


@dataclass
class PatientData:
    patient_id: str | None = None
    display_name: str | None = None
    clinical_context: dict[str, Any] = field(default_factory=dict)
    ecg_records: list[dict[str, Any]] = field(default_factory=list)
    diagnoses: list[dict[str, Any]] = field(default_factory=list)
    missing_fields: list[str] = field(default_factory=list)


class AgentState(TypedDict, total=False):
    doctor_id: str
    patient_id: str
    thread_id: str
    user_message: str
    history: list[Message]
    intent: IntentType
    is_blocked: bool
    security_verified: bool
    security_model_loaded: bool
    security_model_error: str | None
    block_reason: str | None
    cache_hit: bool
    patient_data: PatientData | None
    sources: list[str]
    reply: str
    llm_error: str
