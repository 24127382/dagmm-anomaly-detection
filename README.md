# ECG Anomaly Detection — tiến độ hiện tại

Dự án có baseline phát hiện bất thường ECG bằng DAGMM, pipeline huấn luyện/đánh giá và khung backend/agent ban đầu. Các mục bên dưới phân biệt phần đã có trong code với các tích hợp còn cần triển khai.

## Đã có

- **Baseline DAGMM:** `src/` có loader ECG từ WFDB, preprocessing, mô hình DAGMM, script train trên NSRDB và evaluate trên MIT-BIH. Annotation `.atr` được dùng làm nhãn kỹ thuật cho tập train/đánh giá; không được chuyển thành tiền sử bệnh nhân.
- **Airflow local:** `airflow/dags/dagmm_training_dag.py` định nghĩa pipeline validate dữ liệu, huấn luyện smoke-test và đánh giá khi dữ liệu test sẵn sàng. `docker-compose.yaml` và `Dockerfile` hỗ trợ chạy Airflow local.
- **Schema và repository MVP:** `src/repository/clinical_repository.py` truy cập các bảng `doctors`, `patients`, `ecg_records`, `diagnoses`. Quyền bệnh nhân được kiểm tra theo `patients.primary_doctor_id == doctor_id`; cập nhật finding kiểm tra bác sĩ phụ trách, quyền bệnh nhân và trạng thái review `pending` / `accepted` / `rejected`.
- **LLM/agent framework:** `agent/llm_provider.py` hỗ trợ Groq và OpenAI qua giao diện OpenAI SDK. `AgentState`, `PatientData`, các node `rule_guard`, `chat`, `query_db`, `extract_pii`, `patient_reply` và `agent/graph.py` tạo khung cho hai luồng chat chung và truy vấn dữ liệu được phân quyền.
- **Environment template:** `.env.example` liệt kê cấu hình Supabase, LLM, data/artifact paths và các biến S3 dự kiến. Biến S3 chưa được tiêu thụ bởi implementation hiện tại.
- **Unit tests:** `tests/` kiểm tra preprocessing/model hiện có, quyền repository, trạng thái review, che một số email/số điện thoại và đường đi agent với mock repository/LLM. Để chạy suite, dùng `python -m pytest -q tests` từ thư mục gốc.

## Còn là khung hoặc chưa nối thực tế

- Chưa xác nhận kết nối Supabase thật, migration/schema triển khai, chính sách RLS hoặc cấu hình credentials trong môi trường đích.
- Chưa có S3 client/upload/download; `storage_uri`, `plot_uri`, `explanation_uri` chỉ là metadata tham chiếu trong repository.
- `LLMProvider` chưa có Gemini adapter; `GEMINI_API_KEY` trong template không làm provider này hoạt động.
- PII extraction hiện là regex đơn giản; BIO/BERT chưa được tích hợp và masking chưa bao phủ mọi loại PII.
- Chưa có inference persistence end-to-end (ghi kết quả model/giải thích/plot lên storage và DB) hay Doctor Dashboard.
- DAGMM là baseline ban đầu; chưa có tuyên bố hiệu năng lâm sàng. LIME, ESP32 và AWS deployment là hướng phát triển, chưa được triển khai trong luồng hiện có.
- Các bài test agent/repository dùng mock; chúng không thay thế integration test với Supabase/LLM/Airflow thật.

## Cấu hình local

Sao chép `.env.example` thành `.env`, điền khóa cần thiết cho dịch vụ bạn sử dụng và đặt dữ liệu ECG vào các đường dẫn tương ứng (`TRAIN_DATA_DIR`, `TEST_DATA_DIR`). Không commit `.env` hoặc credentials. Các lệnh train/Airflow có thể ghi model vào `artifacts/`.
