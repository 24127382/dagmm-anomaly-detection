"""Inference-only access to patient ECG records stored as private NPZ objects."""
from __future__ import annotations

from typing import Any

from src.storage.s3 import load_npz


class S3ECGLoader:
    """Resolve repository records and fetch raw signals; never preprocesses them."""

    def __init__(self, repository, *, s3_client=None, signal_key: str = "signal") -> None:
        self.repository = repository
        self.s3_client = s3_client
        self.signal_key = signal_key

    def get_patient_records(self, doctor_id: str, patient_id: str) -> list[dict[str, Any]]:
        return self.repository.list_ecg_records(doctor_id=doctor_id, patient_id=patient_id)

    def load_record(self, record: dict[str, Any]):
        uri = record.get("storage_uri")
        if not uri:
            raise ValueError(f"ECG record {record.get('id')} has no storage_uri")
        signal, metadata = load_npz(uri, client=self.s3_client, signal_key=self.signal_key)
        result = dict(record)
        result["signal"] = signal
        result["npz_metadata"] = metadata
        result["sampling_rate"] = int(record.get("sampling_rate") or metadata.get("sampling_rate", 360))
        return result

    def load_patient_records(self, doctor_id: str, patient_id: str) -> list[dict[str, Any]]:
        return [self.load_record(record) for record in self.get_patient_records(doctor_id, patient_id)]
