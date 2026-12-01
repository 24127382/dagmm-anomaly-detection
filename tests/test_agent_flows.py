from agent.nodes.chat import make_chat_node
from agent.nodes.patient_context import make_patient_reply_node, make_query_db_node
from agent.nodes.security import extract_pii_node, rule_guard_node
from agent.llm_provider import LLMProviderError
from src.repository.clinical_repository import AccessDeniedError


class FakeLLM:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        return "safe reply"


class FailingLLM:
    def generate(self, prompt, **kwargs):
        raise LLMProviderError("Missing GROQ_API_KEY")


class FakeRepository:
    def __init__(self, deny=False):
        self.deny = deny

    def get_patient_context(self, doctor_id, patient_id):
        if self.deny:
            raise AccessDeniedError()
        return {"id": patient_id, "display_name": "Patient A", "clinical_context": {}}

    def list_ecg_records(self, doctor_id, patient_id):
        return [{"id": "ecg1"}]

    def list_patient_diagnoses(self, doctor_id, patient_id):
        return [{"review_status": "pending", "predicted_label": "anomaly"}]


def test_chitchat_flow_calls_llm_and_does_not_need_patient_data():
    llm = FakeLLM()
    state = rule_guard_node({"user_message": "Hello, how are you?"})
    assert state["intent"] == "chitchat"
    result = make_chat_node(llm)({**state, "history": []})
    assert result["reply"] == "safe reply"
    assert len(llm.calls) == 1


def test_llm_provider_failure_returns_clear_error_without_breaking_agent_flow():
    state = rule_guard_node({"user_message": "Hello"})
    result = make_chat_node(FailingLLM())({**state, "history": []})
    assert "không thể tạo phản hồi" in result["reply"]
    assert result["llm_error"] == "Missing GROQ_API_KEY"


def test_query_flow_requires_doctor_and_patient_and_masks_pii_before_llm():
    llm = FakeLLM()
    guard_no_doc = rule_guard_node({"user_message": "Check ECG patient"})
    blocked_no_doc = make_query_db_node(FakeRepository())(guard_no_doc)
    assert blocked_no_doc["intent"] == "blocked"

    guard = rule_guard_node({"user_message": "Check ECG patient", "doctor_id": "d1"})
    assert guard["doctor_id"] == "d1"
    missing_patient = make_query_db_node(FakeRepository())(guard)
    assert missing_patient["intent"] == "clarify"

    retrieved = make_query_db_node(FakeRepository())({**guard, "patient_id": "p1"})
    masked = extract_pii_node({
        **guard,
        "user_message": "Liên hệ me@example.com hoặc 0912345678",
        "patient_data": retrieved["patient_data"],
    })
    assert "me@example.com" not in masked["user_message"]
    assert "0912345678" not in masked["user_message"]
    result = make_patient_reply_node(llm)({**retrieved, **masked, "sources": retrieved["sources"]})
    assert result["reply"] == "safe reply"
    assert "Không tự suy diễn" in llm.calls[0][1]["system_prompt"]


def test_query_denial_is_blocked_without_calling_llm():
    node = make_query_db_node(FakeRepository(deny=True))
    result = node({"doctor_id": "d2", "patient_id": "p1"})
    assert result["intent"] == "blocked"
    assert result["is_blocked"] is True
    assert "p1" not in result["reply"]
