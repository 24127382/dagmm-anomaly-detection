"""Patient matching and private WFDB intake for the ECG review workflow."""
from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from src.storage.s3 import create_s3_client, upload_file


def search_or_create_patient(repository, *, external_code: str | None, display_name: str,
                             primary_doctor_id: str, clinical_context: Any = None,
                             staff_id: str | None = None) -> dict[str, Any]:
    """Match exact external code first, then name; create with a selected doctor."""
    client = repository._client
    code = (external_code or "").strip()
    name = display_name.strip()
    if not name:
        raise ValueError("Tên hiển thị bệnh nhân không được để trống.")
    if not primary_doctor_id:
        raise ValueError("Cần chọn bác sĩ phụ trách.")
    if not staff_id:
        raise ValueError("Staff authentication is required.")
    repository.assert_staff_assigned_to_doctor(staff_id, primary_doctor_id)
    if code:
        rows = client.table("patients").select(
            "id, external_code, primary_doctor_id, display_name, clinical_context, created_at"
        ).eq("external_code", code).limit(1).execute().data or []
        if rows:
            if str(rows[0].get("primary_doctor_id")) != str(primary_doctor_id):
                raise ValueError("Patient is not assigned to the selected doctor.")
            return rows[0]
    rows = client.table("patients").select(
        "id, external_code, primary_doctor_id, display_name, clinical_context, created_at"
    ).ilike("display_name", name).limit(1).execute().data or []
    if rows:
        if str(rows[0].get("primary_doctor_id")) != str(primary_doctor_id):
            raise ValueError("Patient is not assigned to the selected doctor.")
        return rows[0]
    doctor_rows = client.table("doctors").select("id").eq("id", primary_doctor_id).limit(1).execute().data or []
    if not doctor_rows:
        raise ValueError("Không tìm thấy bác sĩ phụ trách đã chọn.")
    payload = {"external_code": code or None, "display_name": name,
               "primary_doctor_id": primary_doctor_id,
               "clinical_context": clinical_context if clinical_context is not None else {}}
    created = client.table("patients").insert(payload).execute().data or []
    if not created:
        raise RuntimeError("Repository không trả về bệnh nhân vừa tạo.")
    return created[0]


def validate_signal(signal: Any, sampling_rate: Any, *, lead_index: int = 0) -> tuple[np.ndarray, int]:
    try:
        rate = int(sampling_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError("Sampling rate không hợp lệ.") from exc
    if not 30 <= rate <= 5000:
        raise ValueError("Sampling rate phải trong khoảng 30–5000 Hz.")
    values = np.asarray(signal, dtype=np.float32)
    if values.ndim not in (1, 2) or values.size < 360:
        raise ValueError("ECG cần có ít nhất 360 mẫu.")
    if values.ndim == 2:
        if lead_index < 0 or lead_index >= values.shape[1]:
            raise ValueError("Lead được chọn không tồn tại trong tín hiệu.")
        values = values[:, lead_index]
    if not np.isfinite(values).all():
        raise ValueError("ECG chứa NaN hoặc vô cực.")
    return values, rate


def read_wfdb(base_path: str | Path, *, wfdb_module=None, lead_index: int = 0) -> tuple[np.ndarray, int]:
    if wfdb_module is None:
        import wfdb as wfdb_module
    record = wfdb_module.rdrecord(str(base_path))
    if record.p_signal is None:
        raise ValueError("WFDB record không có physical signal.")
    return validate_signal(record.p_signal, record.fs, lead_index=lead_index)


def ingest_and_run_e2e(repository, patient: dict[str, Any], *, preset_base: str | Path | None = None,
                       dat_bytes: bytes | None = None, hea_bytes: bytes | None = None,
                       atr_bytes: bytes | None = None, s3_client=None, inference=None,
                       bucket: str | None = None, wfdb_module=None, lead_index: int = 0) -> dict[str, Any]:
    """Read a preset/uploaded WFDB signal, privately store NPZ, register and infer."""
    if (preset_base is None) == (dat_bytes is None or hea_bytes is None):
        raise ValueError("Chọn một preset WFDB hoặc tải đồng thời file .dat và .hea.")
    bucket = bucket or os.getenv("S3_BUCKET")
    if not bucket:
        raise ValueError("Thiếu S3_BUCKET.")
    doctor_id, patient_id = str(patient.get("primary_doctor_id") or ""), str(patient.get("id") or "")
    if not doctor_id or not patient_id:
        raise ValueError("Bệnh nhân cần có id và primary_doctor_id.")
    if preset_base is not None:
        signal, sampling_rate = read_wfdb(preset_base, wfdb_module=wfdb_module, lead_index=lead_index)
    else:
        with tempfile.TemporaryDirectory(prefix="ecg-wfdb-intake-") as temp_dir:
            temp_path = Path(temp_dir)
            header_text = hea_bytes.decode("utf-8", errors="replace")
            first_token = header_text.splitlines()[0].split()[0] if header_text.splitlines() else "uploaded"
            record_stem = Path(first_token).stem or "uploaded"

            # Nếu người dùng đổi tên .hea trên UI nhưng header vẫn trỏ record_stem khác,
            # chuẩn hóa dòng đầu để wfdb luôn trỏ đúng file .dat vừa ghi.
            if header_text.splitlines():
                parts = header_text.splitlines()[0].split()
                parts[0] = record_stem
                lines = [" ".join(parts), *header_text.splitlines()[1:]]
                hea_bytes_fixed = ("\n".join(lines) + ("\n" if header_text.endswith("\n") else "")).encode("utf-8")
            else:
                hea_bytes_fixed = hea_bytes

            base = temp_path / record_stem
            base.with_suffix(".dat").write_bytes(dat_bytes)
            base.with_suffix(".hea").write_bytes(hea_bytes_fixed)
            signal, sampling_rate = read_wfdb(base, wfdb_module=wfdb_module, lead_index=lead_index)
    from src.data.preprocessing import extract_lead_signal, filter_savgol, segment_beats
    selected = extract_lead_signal(signal, 0)
    filtered = filter_savgol(selected)
    segments = segment_beats(filtered, sampling_rate=sampling_rate)
    if not len(segments):
        raise ValueError("Không phát hiện được nhịp ECG đầy đủ để chạy inference.")
    record_id = str(uuid.uuid4())
    client = s3_client or create_s3_client()
    with tempfile.TemporaryDirectory(prefix="ecg-intake-raw-") as temp_dir:
        path = Path(temp_dir) / "signal.npz"
        np.savez_compressed(path, signal=signal, sampling_rate=np.int32(sampling_rate))
        storage_uri = upload_file(path, bucket, f"ecg/raw/{patient_id}/{record_id}/signal.npz", client=client)
    record = repository.create_ecg_record(patient_id, record_id=record_id, storage_uri=storage_uri,
                                          sampling_rate=sampling_rate,
                                          preprocessing_version="wfdb-intake-npz-v1")
    if inference is None:
        # Streamlit executes app/intake_portal/app.py as a top-level script,
        # so `app` can resolve to that script instead of the repository package.
        from src.inference.factory import get_inference
        inference = get_inference(repository)
    result = inference.infer(doctor_id, patient_id, record_id=record.get("id", record_id), persist=True)
    findings = result.get("results") or []
    if not findings:
        raise ValueError("Pipeline không trả kết quả inference.")
    finding = findings[0]
    diagnosis = finding.get("diagnosis") or {}
    return {"patient_id": patient_id, "record_id": record.get("id", record_id),
            "diagnosis_id": diagnosis.get("id"), "anomaly_score": finding.get("anomaly_score"),
            "predicted_label": finding.get("predicted_label"),
            "review_status": diagnosis.get("review_status", finding.get("review_status", "pending"))}
