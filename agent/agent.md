# LangGraph Agent (`agent/`)

Điều phối 2 luồng chính cho dự án: **general chat (`chitchat`)** và **secure patient-context retrieval (`query`)**, đi qua `LLMProvider` và lớp Repository/Service.

## State (`AgentState`)
- `Message`: `role` (`"user" | "assistant" | "system"`), `content: str`, `timestamp: str | None`.
- `PatientData`: `patient_id`, `display_name`, `clinical_context: dict`, `ecg_records: list[dict]`, `diagnoses: list[dict]`, `missing_fields: list[str]`.
- `AgentState` (`TypedDict`):
  - `doctor_id: str`, `thread_id: str`, `user_message: str`
  - `history: list[Message]` (giữ tối đa ~6–10 message gần nhất)
  - `intent: "chitchat" | "query" | "blocked" | "clarify"`
  - `is_blocked: bool`, `block_reason: str | None`, `cache_hit: bool`
  - `patient_data: PatientData | None`, `sources: list[str]`, `reply: str`

## Các Node
- `rule_guard` (`agent/nodes/security.py`): chặn mẫu prompt injection cơ bản, dọn delimiter nguy hiểm (`---`), phân loại intent sơ bộ (`query` / `chitchat`).
- `chat` (`agent/nodes/chat.py`): xử lý câu hỏi chung trong phạm vi hệ thống qua `LLMProvider.generate(...)`.
- `query_db` (`agent/nodes/patient_context.py`): kiểm tra `doctor_id` / `patient_id`, gọi Repository lấy dữ liệu bệnh nhân, bản ghi ECG và `diagnoses`, ghi nhận `missing_fields` và `sources`.
- `extract_pii` (`agent/nodes/security.py`): rule-based PII masking đơn giản trước khi đưa vào LLM; chừa placeholder để cắm model BERT/BIO extract nếu nâng cấp sau.
- `patient_reply` (`agent/nodes/patient_context.py`): gọi `LLMProvider.generate(...)` tổng hợp dựa trên dữ liệu được phép, kèm nguồn tham chiếu và thông tin còn thiếu, không tự suy diễn chẩn đoán.

## Luồng điều hướng (Routing)
1. `START -> rule_guard`
2. Sau `rule_guard`:
   - Nếu `is_blocked == True` -> `END`
   - Nếu `intent == "query"` -> `query_db`
   - Ngược lại (`chitchat`) -> `chat -> END`
3. Sau `query_db`:
   - Nếu `intent` là `"clarify"` hoặc `"blocked"` -> `END`
   - Nếu có dữ liệu hợp lệ -> `extract_pii -> patient_reply -> END`