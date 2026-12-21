"""Standalone staff ECG intake Streamlit app; has no patient authentication state."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = ROOT / "app"
for import_path in (str(ROOT), str(APP_DIR)):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)
load_dotenv(ROOT / ".env")

from intake_portal.service import ingest_and_run_e2e, search_or_create_patient


def get_repository():
    from supabase import create_client
    from src.repository.clinical_repository import ClinicalRepository
    url = os.getenv("SUPABASE_URL") or os.getenv("SUPABASE_PROJECT_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_SECRET_KEY")
    if not url or not key:
        raise ValueError("Thiếu SUPABASE_URL hoặc SUPABASE_SERVICE_ROLE_KEY.")
    return ClinicalRepository(create_client(url, key))


def get_staff_repository(access_token: str):
    from supabase import create_client
    from src.repository.clinical_repository import ClinicalRepository
    url = os.getenv("SUPABASE_URL") or os.getenv("SUPABASE_PROJECT_URL")
    key = os.getenv("SUPABASE_ANON_KEY") or os.getenv("SUPABASE_PUBLISHABLE_KEY")
    if not url or not key or not access_token:
        raise ValueError("Staff sign-in requires SUPABASE_URL, SUPABASE_ANON_KEY, and a valid session.")
    client = create_client(url, key)
    client.postgrest.auth(access_token)
    return ClinicalRepository(client)


def local_presets() -> list[Path]:
    root = ROOT / "data" / "mitdb-1.0.0" / "mit-bih-arrhythmia-database-1.0.0"
    return sorted(root.glob("*.hea"))


def main() -> None:
    import streamlit as st
    st.set_page_config(page_title="ECG Intake & Triage", layout="centered")
    st.title("ECG Intake & Triage Portal")
    st.caption("Nhãn và anomaly score chỉ hỗ trợ bác sĩ rà soát; cần bác sĩ xác nhận.")
    st.warning("Không nhập dữ liệu nhạy cảm vào clinical context. Annotation WFDB .atr không được lưu vào hồ sơ.")
    if not st.session_state.get("staff_id") or not st.session_state.get("access_token"):
        st.subheader("Staff sign-in")
        with st.form("staff_login"):
            email = st.text_input("Email")
            password = st.text_input("Mật khẩu", type="password")
            login = st.form_submit_button("Đăng nhập")
        if not login:
            return
        try:
            from supabase import create_client
            url = os.getenv("SUPABASE_URL") or os.getenv("SUPABASE_PROJECT_URL")
            key = os.getenv("SUPABASE_ANON_KEY") or os.getenv("SUPABASE_PUBLISHABLE_KEY")
            if not url or not key:
                raise ValueError("Set SUPABASE_URL and SUPABASE_ANON_KEY for staff sign-in.")
            response = create_client(url, key).auth.sign_in_with_password({"email": email, "password": password})
            if response.user is None or response.session is None:
                raise ValueError("Supabase Auth did not return a valid session.")
            staff_repo = get_staff_repository(response.session.access_token)
            staff = staff_repo.get_staff_by_auth_user_id(str(response.user.id))
            if not staff or staff.get("active") is False:
                raise ValueError("This account is not an active staff member.")
            st.session_state["staff_id"] = str(staff["id"])
            st.session_state["auth_user_id"] = str(response.user.id)
            st.session_state["access_token"] = response.session.access_token
            st.rerun()
        except Exception as exc:
            st.error(f"Không thể đăng nhập staff: {exc}")
        return
    try:
        repo = get_staff_repository(st.session_state["access_token"])
        backend_repo = get_repository()
        staff_id = st.session_state["staff_id"]
        doctors = repo.list_doctors_for_staff(staff_id)
        if not doctors:
            st.error("Chưa có bác sĩ trong bảng doctors.")
            return
        doctor = st.selectbox("Bác sĩ phụ trách", doctors,
                              format_func=lambda row: f"{row.get('display_name', 'Doctor')} · {row['id']}")
        with st.form("patient"):
            external_code = st.text_input("Mã bệnh nhân (không bắt buộc)")
            display_name = st.text_input("Tên hiển thị bệnh nhân")
            submitted = st.form_submit_button("Tìm hoặc tạo bệnh nhân")
        patient = st.session_state.get("intake_patient")
        if submitted:
            try:
                patient = search_or_create_patient(repo, external_code=external_code,
                    display_name=display_name, primary_doctor_id=str(doctor["id"]), staff_id=staff_id)
                st.session_state["intake_patient"] = patient
                st.success(f"Bệnh nhân sẵn sàng · patient_id={patient['id']}")
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
        if patient:
            mode = st.radio("Nguồn ECG", ["Preset WFDB", "Upload WFDB .dat + .hea"])
            preset = None
            dat = hea = atr = None
            if mode == "Preset WFDB":
                presets = local_presets()
                preset = st.selectbox("WFDB record", presets, format_func=lambda path: path.stem) if presets else None
                if not presets:
                    st.info("Không tìm thấy preset local; upload .dat và .hea để tiếp tục.")
            else:
                dat_file = st.file_uploader("File .dat", type=["dat"], key="wfdb_dat")
                hea_file = st.file_uploader("File .hea", type=["hea"], key="wfdb_hea")
                atr_file = st.file_uploader("File .atr tùy chọn (bỏ qua)", type=["atr"], key="wfdb_atr")
                dat = dat_file.getvalue() if dat_file else None
                hea = hea_file.getvalue() if hea_file else None
                atr = atr_file.getvalue() if atr_file else None
            if st.button("Nạp ECG và chạy rà soát", type="primary"):
                try:
                    result = ingest_and_run_e2e(backend_repo, patient,
                        preset_base=preset.with_suffix("") if preset else None,
                        dat_bytes=dat, hea_bytes=hea, atr_bytes=atr)
                    st.success("Đã tạo kết quả, đang chờ bác sĩ rà soát.")
                    st.write({"patient_id": result["patient_id"], "record_id": result["record_id"],
                              "diagnosis_id": result["diagnosis_id"],
                              "anomaly_score": result["anomaly_score"],
                              "nhãn hỗ trợ rà soát": result["predicted_label"],
                              "review_status": result["review_status"]})
                except (ValueError, OSError, RuntimeError) as exc:
                    st.error(f"Không thể xử lý ECG: {exc}")
    except (ValueError, RuntimeError) as exc:
        st.error(f"Không thể kết nối dịch vụ: {exc}")


if __name__ == "__main__":
    main()
