from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = ROOT / "app"
for import_path in (str(ROOT), str(APP_DIR)):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)
load_dotenv(ROOT / ".env")

import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError
from postgrest.exceptions import APIError
from supabase import create_client
from supabase_auth.errors import AuthError

from agent.llm_provider import LLMProvider, LLMProviderError
from doctor_dashboard.service import (
    anomaly_score_view,
    answer_diagnosis_question,
    create_repository,
    decode_explanation,
    prioritize_pending_diagnoses,
    read_optional_s3_artifact,
    summarize_diagnosis,
)
from src.repository.clinical_repository import AccessDeniedError


def get_repository():
    return create_repository(st.session_state.get("access_token"))


def _supabase_auth_settings() -> tuple[str, str]:
    url = os.getenv("SUPABASE_URL")
    anon_key = os.getenv("SUPABASE_ANON_KEY") or os.getenv("SUPABASE_PUBLISHABLE_KEY")
    if not url or not anon_key:
        raise ValueError("Set SUPABASE_URL and SUPABASE_ANON_KEY for doctor sign-in.")
    return url, anon_key


def _show_login() -> None:
    st.title("ECG Doctor Dashboard")
    st.caption("Đăng nhập bằng tài khoản Supabase đã liên kết với một bác sĩ.")
    with st.form("doctor_login"):
        email = st.text_input("Email")
        password = st.text_input("Mật khẩu", type="password")
        submitted = st.form_submit_button("Đăng nhập")
    if not submitted:
        return
    try:
        url, anon_key = _supabase_auth_settings()
        response = create_client(url, anon_key).auth.sign_in_with_password(
            {"email": email, "password": password}
        )
        if response.user is None or response.session is None:
            st.error("Supabase Auth không trả về phiên đăng nhập hợp lệ.")
            return
        client = create_client(url, anon_key)
        client.postgrest.auth(response.session.access_token)
        from src.repository.clinical_repository import ClinicalRepository
        doctor = ClinicalRepository(client).get_doctor_by_auth_user_id(str(response.user.id))
        if doctor is None:
            st.error("Tài khoản chưa được liên kết với bản ghi doctors.")
            return
        st.session_state["doctor_id"] = str(doctor["id"])
        st.session_state["auth_user_id"] = str(response.user.id)
        st.session_state["access_token"] = response.session.access_token
        st.rerun()
    except (ValueError, APIError, AuthError) as exc:
        st.error(f"Không thể đăng nhập hoặc tải hồ sơ bác sĩ: {exc}")


def _current_doctor() -> dict[str, Any] | None:
    doctor_id = st.session_state.get("doctor_id")
    auth_user_id = st.session_state.get("auth_user_id")
    access_token = st.session_state.get("access_token")
    if not doctor_id or not auth_user_id or not access_token:
        return None
    try:
        url, anon_key = _supabase_auth_settings()
        user = create_client(url, anon_key).auth.get_user(access_token).user
        if user is None or str(user.id) != str(auth_user_id):
            return None
        doctor = get_repository().get_doctor_by_auth_user_id(str(user.id))
        if doctor is None or str(doctor["id"]) != str(doctor_id):
            return None
        return doctor
    except (ValueError, APIError, AuthError):
        return None


def _logout() -> None:
    for key in ("doctor_id", "auth_user_id", "access_token"):
        st.session_state.pop(key, None)


def _diagnosis_label(row: dict[str, Any]) -> str:
    patient = row.get("patient") or {}
    name = patient.get("display_name") or "Bệnh nhân"
    code = patient.get("external_code") or "không có mã"
    return (
        f"{'● ' if row.get('review_status') == 'pending' else ''}"
        f"{name} ({code}) · ECG {row.get('record_id')} · "
        f"{row.get('review_status', 'unknown')}"
    )


def _render_diagnosis(doctor_id: str, diagnosis: dict[str, Any]) -> None:
    repo = get_repository()
    patient = diagnosis.get("patient") or {}
    st.subheader(patient.get("display_name") or "Bệnh nhân")
    st.caption(f"Mã ngoài: {patient.get('external_code') or '—'}")

    columns = st.columns(4)
    columns[0].metric("Record", str(diagnosis.get("record_id") or "—"))
    columns[1].metric("Model", str(diagnosis.get("model_version") or "—"))
    score_view = anomaly_score_view(diagnosis)
    columns[2].metric("Điểm bất thường (0–100)", f"{score_view['score']:.2f}" if isinstance(score_view["score"], (int, float)) else "—",
                      delta=score_view["severity"])
    st.caption(score_view["note"])
    columns[3].metric("Dự đoán", str(diagnosis.get("predicted_label") or "—"))
    st.write(
        f"**Trạng thái:** {diagnosis.get('review_status', '—')}  \n"
        f"**Tạo lúc:** {diagnosis.get('created_at') or '—'}  \n"
        f"**Đã duyệt lúc:** {diagnosis.get('reviewed_at') or '—'}"
    )

    left, right = st.columns(2)
    explanation = None
    with left:
        st.markdown("#### Giải thích")
        uri = diagnosis.get("explanation_uri")
        if not uri:
            st.info("Ca này chưa có artifact giải thích.")
        else:
            try:
                artifact = read_optional_s3_artifact(str(uri))
                if artifact is None:
                    st.info("Ca này chưa có artifact giải thích.")
                else:
                    content, _ = artifact
                    explanation = decode_explanation(content)
                    if isinstance(explanation, (dict, list)):
                        st.json(explanation)
                    else:
                        st.text(explanation)
                    st.download_button(
                        "Tải artifact giải thích",
                        content,
                        file_name="ecg-explanation.json",
                        mime="application/json",
                        key=f"download_explanation_{diagnosis['id']}",
                    )
            except (ValueError, OSError, UnicodeDecodeError, APIError, BotoCoreError, ClientError) as exc:
                st.error(f"Không đọc được artifact giải thích: {exc}")

    with right:
        st.markdown("#### Biểu đồ ECG")
        plot_uri = diagnosis.get("plot_uri")
        if not plot_uri:
            st.info("Chưa có biểu đồ cho ca này.")
        else:
            try:
                artifact = read_optional_s3_artifact(str(plot_uri))
                if artifact is None:
                    st.info("Chưa có biểu đồ cho ca này.")
                else:
                    image, content_type = artifact
                    if content_type.startswith("image/"):
                        st.image(image, use_container_width=True)
                    else:
                        st.warning(f"Artifact có kiểu {content_type}, không phải ảnh.")
                        st.download_button("Tải artifact", image, file_name="ecg-plot")
            except (ValueError, OSError, APIError, BotoCoreError, ClientError) as exc:
                st.error(f"Không đọc được biểu đồ: {exc}")

    st.markdown("#### Tóm tắt hỗ trợ từ Groq")
    summary_key = f"summary_{diagnosis['id']}"
    if st.button("Tạo tóm tắt", key=f"generate_{diagnosis['id']}"):
        if explanation is None:
            st.warning("Cần artifact giải thích để tạo tóm tắt.")
        else:
            try:
                st.session_state[summary_key] = summarize_diagnosis(
                    LLMProvider(),
                    diagnosis,
                    explanation,
                    patient.get("clinical_context"),
                )
            except LLMProviderError as exc:
                st.error(f"Không thể gọi Groq: {exc}")
    if st.session_state.get(summary_key):
        st.info(st.session_state[summary_key])

    _render_diagnosis_chat(doctor_id, diagnosis, explanation)

    st.markdown("#### Bác sĩ duyệt")
    with st.form(f"review_{diagnosis['id']}"):
        note = st.text_area("Ghi chú bác sĩ", value=diagnosis.get("doctor_note") or "")
        decision = st.radio(
            "Quyết định",
            options=("accepted", "rejected"),
            format_func=lambda value: "Chấp nhận" if value == "accepted" else "Từ chối",
            horizontal=True,
        )
        submitted = st.form_submit_button("Lưu duyệt")
    if submitted:
        try:
            repo.update_diagnosis_review(
                doctor_id,
                str(diagnosis["id"]),
                decision,
                doctor_note=note,
            )
            st.success("Đã lưu kết quả duyệt.")
            st.rerun()
        except (AccessDeniedError, ValueError, APIError) as exc:
            st.error(f"Không thể lưu duyệt: {exc}")


def _render_diagnosis_chat(
    doctor_id: str,
    diagnosis: dict[str, Any],
    explanation: Any,
) -> None:
    st.markdown("#### Hỏi đáp với AI về ca hiện tại")
    patient = diagnosis.get("patient") or {}
    diagnosis_id = str(diagnosis.get("id") or "")
    patient_id = str(patient.get("id") or "")
    if not diagnosis_id or not patient_id or str(diagnosis.get("doctor_id")) != str(doctor_id):
        st.error("Không thể mở chat: ca chẩn đoán không khớp bác sĩ hoặc bệnh nhân hiện tại.")
        return

    history_key = f"diagnosis_chat:{doctor_id}:{patient_id}:{diagnosis_id}"
    input_key = f"diagnosis_chat_input:{doctor_id}:{patient_id}:{diagnosis_id}"
    history = st.session_state.setdefault(history_key, [])

    if st.button("Xóa lịch sử chat ca này", key=f"clear_{history_key}"):
        st.session_state.pop(history_key, None)
        st.rerun()

    for message in history:
        if message.get("role") in {"user", "assistant"}:
            with st.chat_message(message["role"]):
                st.markdown(message.get("content", ""))

    question = st.chat_input(
        "Hỏi về kết quả của ca này...",
        key=input_key,
    )
    if not question:
        return

    history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    try:
        answer = answer_diagnosis_question(
            LLMProvider(),
            diagnosis,
            explanation,
            patient.get("clinical_context"),
            history[:-1],
            question,
        )
    except (LLMProviderError, OSError) as exc:
        fallback = "Hiện chưa thể tạo câu trả lời. Vui lòng thử lại sau."
        history.append({"role": "assistant", "content": fallback})
        with st.chat_message("assistant"):
            st.error(f"{fallback} ({exc})")
    else:
        history.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)


def main() -> None:
    st.set_page_config(page_title="ECG Doctor Dashboard", layout="wide")
    doctor = _current_doctor()
    if doctor is None:
        _logout()
        _show_login()
        return

    header, action = st.columns([5, 1])
    header.title("ECG Doctor Dashboard")
    header.caption(f"Đang đăng nhập: {doctor.get('display_name') or doctor['id']}")
    if action.button("Đăng xuất"):
        _logout()
        st.rerun()

    status_label = st.selectbox(
        "Lọc trạng thái",
        ("pending", "accepted", "rejected", "all"),
        format_func=lambda value: "Tất cả" if value == "all" else value,
    )
    try:
        diagnoses = get_repository().list_doctor_diagnoses(
            str(doctor["id"]),
            review_status=None if status_label == "all" else status_label,
        )
    except (ValueError, APIError) as exc:
        st.error(f"Không tải được danh sách chẩn đoán: {exc}")
        return

    diagnoses = prioritize_pending_diagnoses(diagnoses)
    if not diagnoses:
        st.info("Không có ca chẩn đoán phù hợp bộ lọc.")
        return

    st.dataframe(
        [
            {
                "Bệnh nhân": (row.get("patient") or {}).get("display_name"),
                "Mã ngoài": (row.get("patient") or {}).get("external_code"),
                "Record": row.get("record_id"),
                "Model": row.get("model_version"),
                "Điểm bất thường (0–100)": anomaly_score_view(row)["score"],
                "Mức độ": anomaly_score_view(row)["severity"],
                "Dự đoán": row.get("predicted_label"),
                "Trạng thái": row.get("review_status"),
                "Tạo lúc": row.get("created_at"),
            }
            for row in diagnoses
        ],
        use_container_width=True,
        hide_index=True,
    )
    selected_id = st.selectbox(
        "Chọn ca để xem chi tiết",
        options=[str(row["id"]) for row in diagnoses],
        format_func=lambda selected: next(
            _diagnosis_label(row) for row in diagnoses if str(row["id"]) == selected
        ),
    )
    try:
        diagnosis = get_repository().get_diagnosis_for_doctor(str(doctor["id"]), selected_id)
        _render_diagnosis(str(doctor["id"]), diagnosis)
    except (AccessDeniedError, ValueError, APIError) as exc:
        st.error(f"Không tải được chi tiết ca: {exc}")


if __name__ == "__main__":
    main()
