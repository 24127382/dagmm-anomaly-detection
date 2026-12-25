from datetime import datetime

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
    updated = repo.update_diagnosis_review("d1", "x1", "accepted", "Reviewed by doctor")
    assert updated["review_status"] == "accepted"
    assert updated["doctor_note"] == "Reviewed by doctor"
    assert datetime.fromisoformat(updated["reviewed_at"]).tzinfo is not None
    update_query = [q for q in client.queries if q.payload is not None][-1]
    assert ("doctor_id", "d1") in update_query.filters
    assert update_query.payload["review_status"] == "accepted"
    assert update_query.payload["reviewed_at"] == updated["reviewed_at"]


def test_doctor_lookup_is_mapped_by_auth_user_id():
    client = FakeClient({
        "doctors": [
            {"id": "d1", "auth_user_id": "auth-1", "display_name": "Doctor 1"},
            {"id": "d2", "auth_user_id": "auth-2", "display_name": "Doctor 2"},
        ],
    })

    doctor = ClinicalRepository(client).get_doctor_by_auth_user_id("auth-1")

    assert doctor["id"] == "d1"
    assert client.queries[-1].filters == [("auth_user_id", "auth-1")]


def test_staff_doctor_assignment_lookup_and_denial():
    client = FakeClient({
        "staff": [{"id": "s1", "auth_user_id": "auth-s1", "active": True}],
        "staff_doctors": [{"staff_id": "s1", "doctor_id": "d1"}],
        "doctors": [{"id": "d1", "display_name": "Doctor 1"}, {"id": "d2", "display_name": "Doctor 2"}],
    })
    repo = ClinicalRepository(client)
    assert repo.get_staff_by_auth_user_id("auth-s1")["id"] == "s1"
    assert [doctor["id"] for doctor in repo.list_doctors_for_staff("s1")] == ["d1"]
    repo.assert_staff_assigned_to_doctor("s1", "d1")
    with pytest.raises(AccessDeniedError):
        repo.assert_staff_assigned_to_doctor("s1", "d2")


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


def test_doctor_diagnosis_list_is_scoped_and_includes_patient_metadata():
    client = FakeClient({
        "patients": [
            {"id": "p1", "primary_doctor_id": "d1", "display_name": "Patient 1", "external_code": "P-1"},
            {"id": "p2", "primary_doctor_id": "d2", "display_name": "Patient 2", "external_code": "P-2"},
        ],
        "ecg_records": [
            {"id": "r1", "patient_id": "p1"},
            {"id": "r2", "patient_id": "p2"},
        ],
        "diagnoses": [
            {"id": "x1", "record_id": "r1", "doctor_id": "d1", "review_status": "pending"},
            {"id": "x2", "record_id": "r2", "doctor_id": "d2", "review_status": "pending"},
        ],
    })

    diagnoses = ClinicalRepository(client).list_doctor_diagnoses("d1", "pending")

    assert len(diagnoses) == 1
    assert diagnoses[0]["id"] == "x1"
    assert diagnoses[0]["patient"]["display_name"] == "Patient 1"
    assert ("doctor_id", "d1") in client.queries[-1].filters
    assert ("review_status", "pending") in client.queries[-1].filters


def test_review_update_sets_reviewed_at_for_final_decision():
    client = FakeClient({
        "diagnoses": [{"id": "x1", "record_id": "r1", "doctor_id": "d1"}],
        "ecg_records": [{"id": "r1", "patient_id": "p1"}],
        "patients": [{"id": "p1", "primary_doctor_id": "d1"}],
    })

    ClinicalRepository(client).update_diagnosis_review("d1", "x1", "accepted", "Reviewed")

    update_query = [query for query in client.queries if query.payload is not None][-1]
    assert datetime.fromisoformat(update_query.payload["reviewed_at"]).tzinfo is not None
    assert update_query.payload["doctor_note"] == "Reviewed"


def test_load_patient_bundle_queries_each_table_at_most_once():
    client = FakeClient({
        "patients": [{"id": "p1", "primary_doctor_id": "d1", "clinical_context": {"age": 50}}],
        "ecg_records": [{"id": "r1", "patient_id": "p1", "storage_uri": "s3://private/r1"}],
        "diagnoses": [{"id": "x1", "record_id": "r1", "doctor_id": "d1", "review_status": "pending"}],
    })

    bundle = ClinicalRepository(client).load_patient_bundle_for_doctor("d1", "p1", review_status="pending")

    assert bundle["patient"]["id"] == "p1"
    assert [row["id"] for row in bundle["ecg_records"]] == ["r1"]
    assert [row["id"] for row in bundle["diagnoses"]] == ["x1"]
    assert [query.table_name for query in client.queries].count("patients") == 1
    assert [query.table_name for query in client.queries].count("ecg_records") == 1
    assert [query.table_name for query in client.queries].count("diagnoses") == 1
    assert ("review_status", "pending") in client.queries[-1].filters


def test_load_patient_bundle_denies_before_querying_clinical_records():
    client = FakeClient({
        "patients": [{"id": "p1", "primary_doctor_id": "d1"}],
        "ecg_records": [{"id": "r1", "patient_id": "p1"}],
    })

    with pytest.raises(AccessDeniedError):
        ClinicalRepository(client).load_patient_bundle_for_doctor("d2", "p1")

    assert [query.table_name for query in client.queries] == ["patients"]