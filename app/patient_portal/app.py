"""Minimal patient-facing ECG upload and inference portal."""
from __future__ import annotations

import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

SUPPORTED_SUFFIXES = {".npy", ".npz", ".csv"}
DEFAULT_SAMPLING_RATE = 360


def validate_signal(signal: Any) -> np.ndarray:
    """Return a finite, numeric one/two-lead ECG array suitable for the pipeline."""
    values = np.asarray(signal)
    if values.ndim not in (1, 2) or values.size < 360:
        raise ValueError("ECG cần có ít nhất 360 mẫu và tối đa 2 chiều.")
    if values.ndim == 2 and min(values.shape) > 16:
        raise ValueError("ECG nhiều chiều không hợp lệ; hãy dùng mẫu có số lead ở một trục.")
    try:
        values = values.astype(np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("ECG phải chứa dữ liệu số.") from exc
    if not np.isfinite(values).all():
        raise ValueError("ECG chứa NaN hoặc vô cực.")
    if values.ndim == 2 and values.shape[0] <= 16 and values.shape[1] > values.shape[0]:
        values = values.T
    return values


def read_signal_file(name: str, payload: bytes) -> tuple[np.ndarray, int]:
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError("Chỉ nhận file .npy, .npz hoặc .csv.")
    import io
    if suffix == ".npy":
        signal = np.load(io.BytesIO(payload), allow_pickle=False)
        sampling_rate = DEFAULT_SAMPLING_RATE
    elif suffix == ".npz":
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            if "signal" not in archive:
                raise ValueError("File NPZ cần có mảng 'signal'.")
            signal = archive["signal"].copy()
            sampling_rate = int(np.asarray(archive.get("sampling_rate", DEFAULT_SAMPLING_RATE)).reshape(-1)[0])
    else:
        signal = np.loadtxt(io.BytesIO(payload), delimiter=",")
        sampling_rate = DEFAULT_SAMPLING_RATE
    if not 30 <= sampling_rate <= 5000:
        raise ValueError("Sampling rate phải trong khoảng 30–5000 Hz.")
    return validate_signal(signal), sampling_rate


def local_sample_paths() -> list[Path]:
    data_root = ROOT / "data" / "mitdb-1.0.0" / "mit-bih-arrhythmia-database-1.0.0"
    return sorted(data_root.glob("*.hea"))


def read_local_sample(header: Path) -> tuple[np.ndarray, int]:
    import wfdb
    record = wfdb.rdrecord(str(header.with_suffix("")))
    if record.p_signal is None:
        raise ValueError(f"Không đọc được waveform từ {header.name}.")
    return validate_signal(record.p_signal), int(record.fs)


def get_repository():
    from supabase import create_client
    from src.repository.clinical_repository import ClinicalRepository

    url = os.getenv("SUPABASE_URL") or os.getenv("SUPABASE_PROJECT_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_SECRET_KEY")
    if not url or not key:
        raise ValueError("Thiếu SUPABASE_URL hoặc SUPABASE_SERVICE_ROLE_KEY.")
    return ClinicalRepository(create_client(url, key))


def get_inference(repository):
    import torch
    from src.data.s3_loader import S3ECGLoader
    from src.inference.explainer import Explainer
    from src.inference.pipeline import InferenceE2E
    from src.model.inference import AnomalyModel
    from src.storage.s3 import create_s3_client

    checkpoint = Path(os.getenv("ECG_MODEL_CHECKPOINT", ROOT / "artifacts/dagmm_ecg_model.pth"))
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {checkpoint}")
    s3_client = create_s3_client()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AnomalyModel.from_checkpoint(checkpoint, device=device)
    return InferenceE2E(
        model, device=device, repository=repository,
        s3_loader=S3ECGLoader(repository, s3_client=s3_client),
        explainer=Explainer(model, method="shap", max_samples=2),
        s3_client=s3_client, artifact_bucket=os.getenv("S3_BUCKET"),
    )


def submit_ecg(repository, patient: dict[str, Any], signal: np.ndarray, sampling_rate: int, *, s3_client=None, inference=None) -> dict[str, Any]:
    """Store one private NPZ record then run the existing persisted E2E inference."""
    from src.storage.s3 import create_s3_client, upload_file

    bucket = os.getenv("S3_BUCKET")
    if not bucket:
        raise ValueError("Thiếu S3_BUCKET.")
    doctor_id = str(patient.get("primary_doctor_id") or "")
    patient_id = str(patient.get("id") or "")
    if not doctor_id or not patient_id:
        raise ValueError("Bệnh nhân thiếu primary_doctor_id hoặc id.")

    record_id = str(uuid.uuid4())
    key = f"ecg/raw/{patient_id}/{record_id}/signal.npz"
    client = s3_client or create_s3_client()
    with tempfile.TemporaryDirectory(prefix="patient-ecg-") as temp_dir:
        path = Path(temp_dir) / "signal.npz"
        np.savez_compressed(path, signal=validate_signal(signal), sampling_rate=np.int32(sampling_rate))
        storage_uri = upload_file(path, bucket, key, client=client)

    record = repository.create_ecg_record(
        patient_id, record_id=record_id, storage_uri=storage_uri,
        sampling_rate=int(sampling_rate), preprocessing_version="patient-portal-npz-v1",
    )
    flow = inference or get_inference(repository)
    result = flow.infer(doctor_id, patient_id, record_id=record_id, persist=True)
    findings = result.get("results") or []
    if not findings:
        raise ValueError("Pipeline không trả kết quả inference.")
    finding = findings[0]
    diagnosis = finding.get("diagnosis") or {}
    return {
        "record_id": record.get("id", record_id),
        "diagnosis_id": diagnosis.get("id"),
        "anomaly_score": finding.get("anomaly_score"),
        "review_status": diagnosis.get("review_status", finding.get("review_status", "pending")),
        "anomaly_score_note": finding.get("anomaly_score_note", "Điểm hỗ trợ từ mô hình, không phải xác suất chẩn đoán."),
    }


def main() -> None:
    import streamlit as st
    st.set_page_config(page_title="ECG Patient Portal", layout="centered")
    st.title("Gửi ECG để bác sĩ xem xét")
    st.caption("Kết quả là thông tin hỗ trợ quyết định và cần bác sĩ duyệt.")
    st.warning("Điểm bất thường của mô hình không phải chẩn đoán y khoa.")
    try:
        repo = get_repository()
        patient_code = st.text_input("patient_id hoặc mã bệnh nhân demo", placeholder="UUID hoặc DEMO-PAT-001")
        uploaded = st.file_uploader("Tải file ECG", type=["npy", "npz", "csv"])
        sample_paths = local_sample_paths()
        sample = st.selectbox("Hoặc chọn ECG mẫu local", options=[None, *sample_paths],
                              format_func=lambda path: "Không dùng mẫu local" if path is None else path.stem)
        sampling_rate = DEFAULT_SAMPLING_RATE
        signal = None
        if uploaded is not None:
            try:
                signal, sampling_rate = read_signal_file(uploaded.name, uploaded.getvalue())
                st.success(f"ECG hợp lệ · shape={signal.shape} · {sampling_rate} Hz")
            except (ValueError, OSError, EOFError) as exc:
                st.error(str(exc))
        elif sample is not None:
            try:
                signal, sampling_rate = read_local_sample(sample)
                st.success(f"Mẫu ECG {sample.stem} hợp lệ · shape={signal.shape} · {sampling_rate} Hz")
            except (ValueError, OSError, ImportError) as exc:
                st.error(f"Không tải được ECG mẫu: {exc}")
        if st.button("Gửi ECG và chạy phân tích", type="primary", disabled=not patient_code or signal is None):
            try:
                patient = repo.get_patient_by_id_or_external_code(patient_code.strip())
                if not patient:
                    raise ValueError("Không tìm thấy bệnh nhân theo ID hoặc mã đã nhập.")
                result = submit_ecg(repo, patient, signal, sampling_rate)
                st.success("Đã gửi kết quả; đang chờ bác sĩ phụ trách duyệt.")
                a, b, c = st.columns(3)
                a.metric("Record ID", result["record_id"])
                b.metric("Diagnosis ID", result["diagnosis_id"] or "—")
                score = result["anomaly_score"]
                c.metric("Anomaly score · hỗ trợ quyết định", f"{score:.2f}/100" if isinstance(score, (int, float)) else "—")
                st.caption(result["anomaly_score_note"])
                st.info(f"Trạng thái: {result['review_status']} · chờ bác sĩ duyệt")
            except (ValueError, OSError, RuntimeError) as exc:
                st.error(f"Không thể xử lý ECG: {exc}")
    except (ValueError, RuntimeError) as exc:
        st.error(f"Không thể kết nối dịch vụ: {exc}")


if __name__ == "__main__":
    main()