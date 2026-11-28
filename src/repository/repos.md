# Clinical Repository Layer (MVP)

Lớp truy xuất dữ liệu gọn cho 4 bảng trên Supabase/Postgres (`doctors`, `patients`, `ecg_records`, `diagnoses`), đảm bảo kiểm tra quyền bác sĩ trước khi trả dữ liệu bệnh nhân/ECG/finding.

## Ranh giới phân quyền (MVP)
- Ở MVP, quyền truy cập bệnh nhân được kiểm tra theo `patients.primary_doctor_id == doctor_id`.
- Không trả dữ liệu nếu thiếu `doctor_id` hoặc bác sĩ không có quyền với `patient_id` (`AccessDeniedError`).
- Tham chiếu file (`storage_uri`, `plot_uri`, `explanation_uri`) chỉ là đường dẫn private, không tự suy diễn chẩn đoán y khoa hay dùng nhãn `.atr` làm tiền sử bệnh án.

## Các hàm & Input / Output

| Hàm | Input | Output |
| :--- | :--- | :--- |
| `get_doctor_by_id(doctor_id)` | `doctor_id: str` | `dict \| None` (thông tin bác sĩ hoặc `None`) |
| `get_doctor_by_auth_user_id(auth_user_id)` | `auth_user_id: str` | `dict \| None` (thông tin bác sĩ theo `auth_user_id` hoặc `None`) |
| `assert_patient_access(doctor_id, patient_id)` | `doctor_id: str`, `patient_id: str` | `dict` (bản ghi `patients` nếu hợp lệ) hoặc raise `AccessDeniedError` |
| `list_patients_for_doctor(doctor_id)` | `doctor_id: str` | `list[dict]` (danh sách bệnh nhân thuộc `primary_doctor_id`) |
| `get_patient_context(doctor_id, patient_id)` | `doctor_id: str`, `patient_id: str` | `dict` (ngữ cảnh bệnh nhân sau khi đã check quyền) |
| `list_ecg_records(doctor_id, patient_id)` | `doctor_id: str`, `patient_id: str` | `list[dict]` (danh sách `ecg_records` của bệnh nhân sau khi check quyền) |
| `list_patient_diagnoses(doctor_id, patient_id, review_status=None)` | `doctor_id: str`, `patient_id: str`, `review_status: str \| None` | `list[dict]` (danh sách `diagnoses` kèm `review_status`, `anomaly_score`, v.v.) |
| `update_diagnosis_review(doctor_id, diagnosis_id, review_status, doctor_note=None)` | `doctor_id: str`, `diagnosis_id: str`, `review_status: "pending" \| "accepted" \| "rejected"`, `doctor_note: str \| None` | `dict` (bản ghi `diagnoses` sau khi cập nhật review) |