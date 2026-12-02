# ECG Anomaly Detection — tiến độ hiện tại

Dự án có baseline phát hiện bất thường ECG bằng DAGMM, pipeline huấn luyện/đánh giá và khung backend/agent ban đầu. Các mục bên dưới phân biệt phần đã có trong code với các tích hợp còn cần triển khai.

## Đã có

- **Baseline DAGMM:** `src/` có loader ECG từ WFDB, preprocessing, mô hình DAGMM, script train trên NSRDB và evaluate trên MIT-BIH. Annotation `.atr` được dùng làm nhãn kỹ thuật cho tập train/đánh giá; không được chuyển thành tiền sử bệnh nhân.
- **Airflow local:** `airflow/dags/dagmm_training_dag.py` định nghĩa pipeline validate dữ liệu, huấn luyện smoke-test và đánh giá khi dữ liệu test sẵn sàng. `docker-compose.yaml` và `Dockerfile` hỗ trợ chạy Airflow local.
- **Schema và repository MVP:** `src/repository/clinical_repository.py` truy cập các bảng `doctors`, `patients`, `ecg_records`, `diagnoses`. Quyền bệnh nhân được kiểm tra theo `patients.primary_doctor_id == doctor_id`; danh sách và cập nhật chẩn đoán được giới hạn theo `doctor_id`, và review ghi `reviewed_at`.
- **LLM/agent framework:** `agent/llm_provider.py` gọi Groq Chat Completions (hoặc OpenAI-compatible endpoint) bằng HTTP, không cần SDK LLM. Cấu hình Groq mặc định là `openai/gpt-oss-120b`; lỗi thiếu key, timeout và HTTP được trả về dưới dạng `LLMProviderError`.
- **Doctor Dashboard:** `app/doctor_dashboard/` cung cấp giao diện Streamlit để bác sĩ đăng nhập qua Supabase Auth, xem/lọc các ca, đọc artifacts S3, yêu cầu tóm tắt Groq, chat theo từng ca và duyệt chẩn đoán. Chat/tóm tắt chỉ nhận các trường kết quả được cho phép và `clinical_context`; hồ sơ bác sĩ được ánh xạ từ `doctors.auth_user_id`, service-role key chỉ dùng phía server.
- **Environment template:** `.env.example` liệt kê cấu hình Supabase, Groq, data/artifact paths và AWS/S3. `src/storage/s3.py` hỗ trợ lưu trữ riêng tư; Dashboard đọc artifact qua backend, không đưa credentials S3 ra client.
- **Unit tests:** `tests/` kiểm tra preprocessing/model hiện có, quyền repository, trạng thái review, che một số email/số điện thoại và đường đi agent với mock repository/LLM. Để chạy suite, dùng `python -m pytest -q tests` từ thư mục gốc.

## Còn là khung hoặc chưa nối thực tế

- Chưa xác nhận kết nối Supabase thật, migration/schema triển khai, chính sách RLS hoặc cấu hình credentials trong môi trường đích. Dashboard cần tài khoản Supabase Auth liên kết `doctors.auth_user_id`.
- Dashboard hiểu artifact là `s3://bucket/key`; `plot_uri` chưa được pipeline inference hiện tại tạo ra, nên giao diện hiển thị trạng thái chưa có biểu đồ nếu URI rỗng.
- `LLMProvider` chưa có Gemini adapter.
- PII extraction hiện là regex đơn giản; BIO/BERT chưa được tích hợp và masking chưa bao phủ mọi loại PII.
- Chưa có inference persistence end-to-end (ghi kết quả model/giải thích/plot lên storage và DB) hay Doctor Dashboard.
- DAGMM là baseline ban đầu; chưa có tuyên bố hiệu năng lâm sàng. LIME, ESP32 và AWS deployment là hướng phát triển, chưa được triển khai trong luồng hiện có.
- Các bài test agent/repository dùng mock; chúng không thay thế integration test với Supabase/LLM/Airflow thật.

## Cấu hình local

Sao chép `.env.example` thành `.env`, điền `SUPABASE_URL`, `SUPABASE_ANON_KEY` (hoặc alias `SUPABASE_KEY`), `SUPABASE_SERVICE_ROLE_KEY`, `GROQ_API_KEY`, `S3_BUCKET` và thông tin AWS credentials/region hoặc cấu hình AWS credential chain. Không commit `.env` hoặc credentials. Tài khoản đăng nhập cần có cùng `auth_user_id` trong bảng `doctors`.

Cài dependency bằng `pip install -r requirements.txt`, sau đó từ thư mục gốc chạy:

```powershell
streamlit run app\doctor_dashboard\app.py
```

Có thể đổi model bằng `GROQ_MODEL`; mặc định là `openai/gpt-oss-120b`. `LLM_TIMEOUT` đặt timeout request. Tóm tắt Groq chỉ nhận `anomaly_score`, `predicted_label`, artifact giải thích và `clinical_context` nếu có; không dùng annotation `.atr` hay dữ liệu ECG thô.
