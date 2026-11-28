import pytest

from src.repository.clinical_repository import AccessDeniedError, ClinicalRepository


class Result:
    def __init__(self, data):
        self.data = data


class Query:
    def __init__(self, client, table):
        self.client = client
        self.table_name = table
        self.filters = []
        self.payload = None

    def select(self, *_args):
        return self

    def eq(self, key, value):
        self.filters.append((key, value))
        return self

    def limit(self, *_args):
        return self

    def order(self, *_args, **_kwargs):
        return self

    def in_(self, key, values):
        self.filters.append((key, values))
        return self

    def update(self, payload):
        self.payload = payload
        return self

    def execute(self):
        self.client.queries.append(self)
        rows = self.client.data.get(self.table_name, [])
        for key, value in self.filters:
            if isinstance(value, list):
                rows = [row for row in rows if row.get(key) in value]
            else:
                rows = [row for row in rows if str(row.get(key)) == str(value)]
        if self.payload is not None:
            for row in rows:
                row.update(self.payload)
        return Result(rows)


class FakeClient:
    def __init__(self, data):
        self.data = data
        self.queries = []

    def table(self, name):
        return Query(self, name)


def test_patient_access_requires_primary_doctor_and_nonempty_ids():
    repo = ClinicalRepository(FakeClient({"patients": [{"id": "p1", "primary_doctor_id": "d1"}]}))
    assert repo.assert_patient_access("d1", "p1")["id"] == "p1"
    with pytest.raises(AccessDeniedError):
        repo.assert_patient_access("d2", "p1")
    with pytest.raises(AccessDeniedError):
        repo.assert_patient_access("", "p1")
    with pytest.raises(AccessDeniedError):
        repo.assert_patient_access("d1", "")


def test_update_review_is_scoped_and_status_validated():
    client = FakeClient({
        "diagnoses": [{"id": "x1", "record_id": "r1", "doctor_id": "d1", "review_status": "pending"}],
        "ecg_records": [{"id": "r1", "patient_id": "p1"}],
        "patients": [{"id": "p1", "primary_doctor_id": "d1"}],
    })
    repo = ClinicalRepository(client)
    with pytest.raises(ValueError):
        repo.update_diagnosis_review("d1", "x1", "unknown")
    updated = repo.update_diagnosis_review("d1", "x1", "accepted")
    assert updated["review_status"] == "accepted"
    update_query = [q for q in client.queries if q.payload is not None][-1]
    assert ("doctor_id", "d1") in update_query.filters


def test_diagnosis_review_filter_rejects_unknown_status_and_filters_valid_status():
    client = FakeClient({
        "patients": [{"id": "p1", "primary_doctor_id": "d1"}],
        "ecg_records": [{"id": "r1", "patient_id": "p1"}],
        "diagnoses": [
            {"id": "x1", "record_id": "r1", "doctor_id": "d1", "review_status": "pending"},
            {"id": "x2", "record_id": "r1", "doctor_id": "d1", "review_status": "accepted"},
        ],
    })
    repo = ClinicalRepository(client)
    with pytest.raises(ValueError):
        repo.list_patient_diagnoses("d1", "p1", "draft")

    pending_rows = repo.list_patient_diagnoses("d1", "p1", "pending")
    assert len(pending_rows) == 1
    assert pending_rows[0]["id"] == "x1"