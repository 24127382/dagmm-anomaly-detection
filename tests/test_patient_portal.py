import numpy as np
import pytest

from app.patient_portal import app as portal


class FakeRepository:
    def __init__(self):
        self.record = None

    def create_ecg_record(self, patient_id, **kwargs):
        self.record = {"id": kwargs["record_id"], "patient_id": patient_id, **kwargs}
        return self.record


class FakeS3:
    def __init__(self):
        self.uploads = []

    def upload_file(self, path, bucket, key, **kwargs):
        self.uploads.append((bucket, key, path))


class FakeInference:
    def __init__(self):
        self.call = None

    def infer(self, doctor_id, patient_id, **kwargs):
        self.call = (doctor_id, patient_id, kwargs)
        return {"results": [{
            "record_id": kwargs["record_id"], "anomaly_score": 72.5,
            "anomaly_score_note": "not a probability", "review_status": "pending",
            "diagnosis": {"id": "diag-1", "review_status": "pending"},
        }]}


def test_validate_signal_rejects_bad_values():
    with pytest.raises(ValueError):
        portal.validate_signal(np.array([1, 2, 3]))
    with pytest.raises(ValueError):
        portal.validate_signal(np.full(360, np.nan))


def test_upload_registers_private_npz_and_runs_pending_inference(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "private-bucket")
    repository, s3, inference = FakeRepository(), FakeS3(), FakeInference()
    monkeypatch.setattr(portal, "upload_file", None, raising=False)
    import src.storage.s3 as storage
    monkeypatch.setattr(storage, "upload_file", lambda path, bucket, key, **kwargs: s3.upload_file(path, bucket, key) or f"s3://{bucket}/{key}")

    result = portal.submit_ecg(
        repository, {"id": "p1", "primary_doctor_id": "d1"},
        np.sin(np.linspace(0, 40, 1000)), 360, s3_client=s3, inference=inference,
    )

    assert repository.record["storage_uri"].startswith("s3://private-bucket/")
    assert result["record_id"] == inference.call[2]["record_id"]
    assert inference.call[:2] == ("d1", "p1")
    assert inference.call[2]["persist"] is True
    assert result["diagnosis_id"] == "diag-1"
    assert result["review_status"] == "pending"
    assert result["anomaly_score"] == 72.5


def test_read_npz_requires_signal():
    import io
    stream = io.BytesIO()
    np.savez(stream, samples=np.ones(400))
    with pytest.raises(ValueError, match="signal"):
        portal.read_signal_file("ecg.npz", stream.getvalue())