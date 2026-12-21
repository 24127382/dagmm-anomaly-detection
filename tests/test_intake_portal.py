import numpy as np
import pytest

from app.intake_portal.service import ingest_and_run_e2e, search_or_create_patient


class Result:
    def __init__(self, data):
        self.data = data


class Query:
    def __init__(self, client, table):
        self.client, self.table_name, self.filters = client, table, []
        self.payload = None

    def select(self, *_): return self
    def eq(self, key, value): self.filters.append((key, value, False)); return self
    def ilike(self, key, value): self.filters.append((key, value, True)); return self
    def limit(self, _): return self
    def insert(self, payload): self.payload = payload; return self
    def execute(self):
        if self.payload is not None:
            row = {"id": "p-new", **self.payload}
            self.client.tables.setdefault(self.table_name, []).append(row)
            return Result([row])
        rows = self.client.tables.get(self.table_name, [])
        for key, value, insensitive in self.filters:
            rows = [r for r in rows if (str(r.get(key, "")).lower() == str(value).lower() if insensitive else r.get(key) == value)]
        return Result(rows[:1])


class Client:
    def __init__(self, tables): self.tables = tables
    def table(self, name): return Query(self, name)


class Repository:
    def __init__(self, tables): self._client = Client(tables); self.record = None
    def assert_staff_assigned_to_doctor(self, staff_id, doctor_id):
        if not staff_id or doctor_id not in self._client.tables.get("assigned_doctors", {}).get(staff_id, []):
            from src.repository.clinical_repository import AccessDeniedError
            raise AccessDeniedError("Staff is not assigned to this doctor.")
    def create_ecg_record(self, patient_id, **kwargs):
        self.record = {"patient_id": patient_id, **kwargs}
        return {"id": kwargs["record_id"]}


def test_search_patient_existing_exact_code_and_name():
    rows = [{"id": "p1", "external_code": "EXT-1", "display_name": "Alice", "primary_doctor_id": "d1"}]
    repo = Repository({"patients": rows, "doctors": [{"id": "d1"}], "assigned_doctors": {"s1": ["d1"]}})
    assert search_or_create_patient(repo, external_code="EXT-1", display_name="ignored",
                                    primary_doctor_id="d1", staff_id="s1")["id"] == "p1"
    repo._client.tables["patients"] = [{"id": "p2", "external_code": "OTHER", "display_name": "Alice", "primary_doctor_id": "d1"}]
    assert search_or_create_patient(repo, external_code="new", display_name="alice",
                                    primary_doctor_id="d1", staff_id="s1")["id"] == "p2"


def test_search_patient_creates_with_doctor_without_atr_context():
    repo = Repository({"patients": [], "doctors": [{"id": "d1"}], "assigned_doctors": {"s1": ["d1"]}})
    result = search_or_create_patient(repo, external_code="E1", display_name="New patient",
                                      primary_doctor_id="d1", staff_id="s1", clinical_context={"known": "x"})
    assert result["primary_doctor_id"] == "d1"
    assert result["clinical_context"] == {"known": "x"}


def test_staff_assignment_is_required_and_unassigned_doctor_denied():
    from src.repository.clinical_repository import AccessDeniedError
    repo = Repository({"patients": [], "doctors": [{"id": "d1"}], "assigned_doctors": {"s1": ["d1"]}})
    with pytest.raises(ValueError, match="authentication"):
        search_or_create_patient(repo, external_code=None, display_name="New", primary_doctor_id="d1")
    with pytest.raises(AccessDeniedError):
        search_or_create_patient(repo, external_code=None, display_name="New", primary_doctor_id="d2", staff_id="s1")


def test_ingest_wfdb_upload_private_storage_and_pending_e2e(monkeypatch):
    import src.data.preprocessing as preprocessing
    monkeypatch.setattr(preprocessing, "segment_beats", lambda *_a, **_kw: np.ones((1, 360), np.float32))
    monkeypatch.setattr("app.intake_portal.service.upload_file", lambda path, bucket, key, **_kw: f"s3://{bucket}/{key}")
    class WFDB:
        @staticmethod
        def rdrecord(base):
            assert base.endswith("wfdb")
            return type("Record", (), {"p_signal": np.ones((500, 2), np.float32), "fs": 360})()
    class Inference:
        def infer(self, doctor, patient, **kwargs):
            assert (doctor, patient, kwargs["persist"]) == ("d1", "p1", True)
            return {"results": [{"anomaly_score": 61.0, "predicted_label": "anomaly",
                                  "diagnosis": {"id": "dx1", "review_status": "pending"}}]}
    repo = Repository({})
    result = ingest_and_run_e2e(repo, {"id": "p1", "primary_doctor_id": "d1"},
        dat_bytes=b"wfdb data", hea_bytes=b"wfdb header", atr_bytes=b"do not use",
        bucket="private", inference=Inference(), wfdb_module=WFDB)
    assert result["diagnosis_id"] == "dx1"
    assert result["review_status"] == "pending"
    assert repo.record["storage_uri"].startswith("s3://private/")
    assert repo.record["sampling_rate"] == 360


def test_ingest_rejects_invalid_sampling_rate():
    class WFDB:
        @staticmethod
        def rdrecord(_): return type("Record", (), {"p_signal": np.ones(500), "fs": 0})()
    with pytest.raises(ValueError, match="Sampling rate"):
        from app.intake_portal.service import read_wfdb
        read_wfdb("sample", wfdb_module=WFDB)


def test_intake_imports_shared_inference_factory_from_real_package_path():
    from app.intake_portal import service
    from src.inference.factory import get_inference

    assert service.__file__.endswith("app/intake_portal/service.py") or service.__file__.endswith("app\\intake_portal\\service.py")
    assert get_inference.__module__ == "src.inference.factory"
