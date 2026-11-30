"""Seed synthetic patient/ECG metadata and WFDB signals to S3."""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np
import wfdb
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.storage.s3 import create_s3_client, upload_file

DOCTORS = (
    {"display_name": "Bác sĩ Nguyễn Minh Anh"},
    {"display_name": "Bác sĩ Trần Quốc Bảo"},
)
PATIENTS = (
    {"external_code": "DEMO-PAT-001", "display_name": "Nguyễn An Bình", "doctor_index": 0, "source_record": "100"},
    {"external_code": "DEMO-PAT-002", "display_name": "Trần Minh Châu", "doctor_index": 0, "source_record": "101"},
    {"external_code": "DEMO-PAT-003", "display_name": "Lê Gia Hân", "doctor_index": 1, "source_record": "102"},
)


def read_waveform(data_dir: Path, record_id: str) -> tuple[np.ndarray, int]:
    base = data_dir / record_id
    if not base.with_suffix(".hea").is_file() or not base.with_suffix(".dat").is_file():
        raise FileNotFoundError(f"WFDB record requires {base}.hea and {base}.dat")
    record = wfdb.rdrecord(str(base))  # .atr is deliberately never read or used as medical history.
    if record.p_signal is None or not record.p_signal.size:
        raise ValueError(f"WFDB record has no physical signal: {record_id}")
    return np.asarray(record.p_signal, dtype=np.float32), int(record.fs)


def require(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def seed(*, dry_run: bool, data_dir: Path) -> None:
    load_dotenv(ROOT / ".env")
    bucket = os.getenv("S3_BUCKET", "ecg-patient-anomaly-detection-522355658956-ap-southeast-2-an")
    prepared = []
    for patient in PATIENTS:
        signal, sampling_rate = read_waveform(data_dir, patient["source_record"])
        patient_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"ecg-demo:{patient['external_code']}"))
        record_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"ecg-demo-record:{patient['external_code']}"))
        key = f"ecg/raw/{patient_id}/{record_id}/signal.npz"
        prepared.append((patient, patient_id, record_id, signal, sampling_rate, key))

    if dry_run:
        for patient, patient_id, record_id, signal, sampling_rate, key in prepared:
            print(f"DRY RUN patient_id={patient_id} external_code={patient['external_code']} record_id={record_id} shape={signal.shape} sampling_rate={sampling_rate} uri=s3://{bucket}/{key}")
        print(f"DRY RUN ready: {len(DOCTORS)} doctors, {len(prepared)} patients, {len(prepared)} ECG records; no remote writes.")
        return

    from supabase import create_client

    url = os.getenv("SUPABASE_URL") or os.getenv("SUPABASE_PROJECT_URL")
    service_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_SECRET_KEY")
    if not url or not service_key:
        raise RuntimeError("Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in .env.")
    supabase = create_client(url, service_key)

    doctors = []
    for doctor in DOCTORS:
        matches = supabase.table("doctors").select("id, display_name").eq("display_name", doctor["display_name"]).limit(1).execute().data or []
        doctors.append(matches[0] if matches else (supabase.table("doctors").insert(doctor).execute().data or [])[0])

    patients = []
    for patient, patient_id, *_ in prepared:
        row = {"id": patient_id, "external_code": patient["external_code"], "display_name": patient["display_name"],
               "primary_doctor_id": doctors[patient["doctor_index"]]["id"], "clinical_context": {}}
        result = supabase.table("patients").upsert([row]).execute().data or []
        patients.append(result[0] if result else row)

    s3 = create_s3_client()
    summaries = []
    for patient, patient_id, record_id, signal, sampling_rate, key in prepared:
        with tempfile.TemporaryDirectory(prefix="ecg-seed-") as temp_dir:
            packed = Path(temp_dir) / "signal.npz"
            np.savez_compressed(packed, signal=signal, sampling_rate=np.int32(sampling_rate))
            uri = upload_file(packed, bucket, key, client=s3)
        row = {"id": record_id, "patient_id": patient_id, "storage_uri": uri,
               "sampling_rate": sampling_rate, "preprocessing_version": "wfdb-raw-npz-v1"}
        supabase.table("ecg_records").upsert([row]).execute()
        summaries.append((patient_id, record_id, uri))

    print(f"Seed complete: {len(doctors)} doctors, {len(patients)} patients, {len(summaries)} ECG records; bucket={bucket}")
    for patient_id, record_id, uri in summaries:
        print(f"patient_id={patient_id} record_id={record_id} uri={uri}")


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate source records without remote writes")
    parser.add_argument("--data-dir", type=Path, default=Path(os.getenv("TRAIN_DATA_DIR", "./data/nsrdb")))
    args = parser.parse_args()
    data_dir = args.data_dir if args.data_dir.is_absolute() else ROOT / args.data_dir
    seed(dry_run=args.dry_run, data_dir=data_dir)


if __name__ == "__main__":
    main()
