from __future__ import annotations

from typing import Any

from agent.llm_provider import LLMProvider, LLMProviderError
from agent.state import AgentState


def make_chat_node(llm: LLMProvider) -> Any:
    def chat_node(state: AgentState) -> AgentState:
        msg = state.get("user_message", "")
        history = state.get("history", [])[-8:]

        system_prompt = (
            "Bạn là trợ lý hỗ trợ hệ thống phân tích ECG cho bác sĩ. "
            "Không tự nhận là bác sĩ điều trị và không bịa thông tin bệnh nhân."
        )
        prompt = f"Lịch sử hội thoại gần đây: {history}\nCâu hỏi: {msg}"
        try:
            reply = llm.generate(prompt, system_prompt=system_prompt)
        except LLMProviderError as exc:
            return {
                "reply": "Hiện không thể tạo phản hồi từ dịch vụ ngôn ngữ. Vui lòng thử lại sau.",
                "llm_error": str(exc),
            }
        return {"reply": reply}

    return chat_node