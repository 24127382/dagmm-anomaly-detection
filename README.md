# ECG Anomaly Detection

## Mục lục

- [ECG Anomaly Detection](#ecg-anomaly-detection)
  - [Mục lục](#mục-lục)
  - [Tổng quan](#tổng-quan)
  - [Trạng thái hiện tại](#trạng-thái-hiện-tại)
    - [Đã có / đã cập nhật](#đã-có--đã-cập-nhật)
    - [Phần còn hoàn thiện / lưu ý vận hành](#phần-còn-hoàn-thiện--lưu-ý-vận-hành)
  - [Thay đổi gần đây](#thay-đổi-gần-đây)
    - [Inference và Personalize](#inference-và-personalize)
    - [Security và Agent](#security-và-agent)
    - [Score, ECG plot và Dashboard](#score-ecg-plot-và-dashboard)
  - [Cài đặt và cấu hình](#cài-đặt-và-cấu-hình)

## Tổng quan

Repository gồm ba luồng chính:

1. **ECG inference:** Đọc dữ liệu ECG từ private S3, tiền xử lý và phân đoạn nhịp, chạy mô hình DAGMM (có hỗ trợ hook trộn điểm cá nhân hóa), sinh explanation và ảnh ECG plot lên S3, và tùy chọn lưu bản ghi `diagnosis` vào Supabase.
2. **Agent:** Phân loại yêu cầu bằng rule guard, tùy chọn xác minh prompt bằng mô hình bảo mật DistilBERT qua bước `verify_node`, rồi mới chuyển tiếp sang truy vấn repository hoặc LLM.
3. **Doctor Dashboard:** Ứng dụng Streamlit dùng Supabase Auth và repository để xem/duyệt `diagnosis`, đọc artifacts riêng tư từ S3, hiển thị ảnh ECG qua `plot_uri`, và hỗ trợ tóm tắt/chat trong phạm vi quyền truy cập.

> **Lưu ý an toàn:** Kết quả từ mô hình chỉ hỗ trợ bác sĩ rà soát, không thay thế chẩn đoán hay quyết định lâm sàng[cite: 1]. Nhãn `.atr` trong WFDB chỉ là nhãn kỹ thuật phục vụ nghiên cứu/đánh giá, không phải tiền sử bệnh án[cite: 1]. Dữ liệu bệnh nhân tải lên không được tự động đưa vào tập huấn luyện.

## Trạng thái hiện tại

### Đã có / đã cập nhật

| Hạng mục | Hiện trạng trong repository |
|---|---|
| DAGMM baseline & inference | `src/model/dagmm.py`, `src/model/inference.py` và `src/inference/pipeline.py` hỗ trợ nạp checkpoint local, tính anomaly energy và xử lý record ECG[cite: 1]. |
| Personal score blending | `AnomalyModel.predict(..., personal_scores=..., personal_weight=...)` hỗ trợ trộn điểm cá nhân (mặc định `PERSONALIZE_WEIGHT=0.2`); nếu không có score hợp lệ thì dùng DAGMM đơn lẻ. `src/model/models.py` cung cấp facade `load_model()` và `AnomalyModel.from_huggingface()` hỗ trợ tải từ Hugging Face Hub hoặc đường dẫn local. |
| Security model & graph | `DistilBertSecurityModel` trong `agent/nodes/security.py` hỗ trợ local/Hugging Face cùng cơ chế bật/tắt ở cấp instance (`enabled`, `enable()`, `disable()`). Graph trong `agent/graph.py` nối `rule_guard → load_security_model → verify_node` trước các nhánh `query_db` / `chat`. |
| Prompt injection dataset | `src/data/prompt_injection_dataset.py` tải dataset `3nesdeniz/agentic-prompt-injection-boundary-pairs`, hỗ trợ cấu hình `split`/`cache`/`token`, kiểm tra cột `text`, `label` và đọc metadata `attack_family`/`category` nếu có. |
| Airflow training DAGs | `airflow/dags/` có DAG `ecg_dagmm_training_pipeline` (huấn luyện/đánh giá DAGMM) và `prompt_injection_security_model_training` (huấn luyện/đánh giá DistilBERT trên corpus prompt injection)[cite: 3, 4]. |
| Score chuẩn hóa & ECG plot | `src/inference/scoring.py` ánh xạ raw energy sang thang `0–100` (logistic scale, mặc định `Medium` từ `35`, `High` từ `70`). `src/inference/plotting.py` sinh ảnh PNG ECG và upload cùng explanation/summary lên S3. |
| Doctor Dashboard | `app/doctor_dashboard/` hiển thị score, mức độ, nhãn, trạng thái duyệt, artifacts và ảnh ECG qua `diagnoses.plot_uri`[cite: 1]. |
| Repository & phân quyền | `src/repository/clinical_repository.py` kiểm soát quyền bác sĩ/bệnh nhân và giới hạn dữ liệu theo bác sĩ phụ trách; schema `diagnoses` đã có `plot_uri`. |

> `PERSONALIZE_WEIGHT` hiện là **hook trộn điểm cá nhân hóa truyền từ caller vào `predict()`**, không phải tích hợp AWS Personalize. Script `scripts/inference_e2e.py` hiện chưa tự truy xuất personal profile/scores.

### Phần còn hoàn thiện / lưu ý vận hành

- **DistilBERT mặc định tắt:** Trong graph mặc định, `SECURITY_MODEL_ENABLED=false`. Khi bật, cần trỏ tới checkpoint đã fine-tune có classifier head cho prompt injection (base `distilbert-base-uncased` chưa được fine-tune cho bài toán này). Nếu bật model nhưng tải lỗi hoặc không xác định được nhãn an toàn, luồng sẽ chặn trước khi truy cập DB/LLM.
- **Thứ tự nạp weight security:** `SECURITY_MODEL_PATH` được ưu tiên kiểm tra trước; nếu không dùng được sẽ thử `SECURITY_MODEL_ID` từ Hugging Face. Cần đảm bảo có dependencies (`transformers`, `datasets`, `torch`), cache/dung lượng và kết nối mạng khi tải lần đầu.
- **Airflow Compose & biến môi trường:** Service `airflow` trong `docker-compose.yaml` không tự nạp file `.env` từ host (`env_file` chưa cấu hình). Các biến môi trường cho DAG trong container cần khai báo trực tiếp trong `environment` của service `airflow`.
- **Cấu hình DAGMM:** `ecg_dagmm_training_dag.py` đọc `TRAIN_DATA_DIR`, `TEST_DATA_DIR`, `SMOKE_TEST` (mặc định trỏ tới dữ liệu NSRDB/MIT-BIH trong `data/`), nhưng nhiều tham số huấn luyện vẫn hard-code thay vì nạp tự động từ `configs/dagmm.yaml`.
- **Hạ tầng, MCP & báo cáo:** Cần cấu hình đầy đủ credentials Supabase/S3/LLM theo môi trường thực tế. Các phần như MCP integration, kiểm tra/triển khai hạ tầng (ví dụ Terraform) và hoàn thiện báo cáo tổng kết vẫn đang tiếp tục triển khai.
- **CLI inference E2E:** `scripts/inference_e2e.py` hiện nhận checkpoint local qua `--checkpoint`; tải model trực tiếp từ Hugging Face hiện nằm ở lớp Python API.

## Thay đổi gần đây

### Inference và Personalize
- Thêm `src/model/models.py` (`load_model()`) và `AnomalyModel.from_huggingface()` trong `src/model/inference.py` để hỗ trợ tải checkpoint từ Hugging Face Hub hoặc đường dẫn local.
- Bổ sung trộn điểm cá nhân hóa trong `AnomalyModel.predict(..., personal_scores=..., personal_weight=0.2)` với chuẩn hóa theo batch và fallback an toàn về điểm DAGMM khi thiếu score cá nhân hợp lệ.

### Security và Agent
- Thêm `DistilBertSecurityModel`, `load_security_model_node` và `verify_node` trong `agent/nodes/security.py`, nối vào `agent/graph.py` (`rule_guard → load_security_model → verify_node`) trước nhánh xử lý chính.
- Hỗ trợ bật/tắt security model ở cấp class/instance hoặc qua `SECURITY_MODEL_ENABLED`, vẫn giữ `rule_guard` khi tắt model.
- Thêm `src/data/prompt_injection_dataset.py` và DAG `airflow/dags/prompt_injection_security_model_training.py` lưu model/tokenizer cùng `metrics.json` vào `SECURITY_MODEL_OUTPUT_DIR`[cite: 3].

### Score, ECG plot và Dashboard
- Thêm `src/inference/scoring.py` để quy đổi raw anomaly energy sang thang `0–100` kèm mức `Low` / `Medium` / `High` (giữ raw score và metadata trong artifact summary).
- Thêm `src/inference/plotting.py` tạo ảnh PNG ECG, upload lên S3 (`image/png`), truyền `plot_uri` vào `create_diagnosis()` và hiển thị trên Doctor Dashboard.

## Cài đặt và cấu hình

### Staff authentication and row security

Apply `supabase/migrations/002_staff_and_rls.sql` after the existing core schema. Create a `public.staff` row linked to each staff member's Supabase Auth user and add that row's permitted doctors to `public.staff_doctors`. Intake signs in with Supabase Auth and uses the user's JWT to list assigned doctors and create or match patients. S3 uploads and post-inference diagnosis persistence remain on the trusted server/worker service-role path. Doctor Dashboard clinical reads and review updates use the signed-in doctor's JWT. Set `DASHBOARD_ALLOW_SERVICE_ROLE_FALLBACK=true` only for explicit local/test compatibility; never enable it in a user-facing deployment. Configure `SUPABASE_URL`, `SUPABASE_ANON_KEY` (or `SUPABASE_PUBLISHABLE_KEY`), and the server-only `SUPABASE_SERVICE_ROLE_KEY`.

Chạy từ thư mục gốc repository (ví dụ trên PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt pytest
Copy-Item .env.example .env
