from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol


class SupabaseLikeClient(Protocol):
    def table(self, table_name: str) -> Any: ...


@dataclass(frozen=True)
class AccessDeniedError(PermissionError):
    message: str = "Doctor does not have access to this resource."

    def __str__(self) -> str:
        return self.message


class ClinicalRepository:
    """Repository gọn cho 4 bảng MVP: doctors, patients, ecg_records, diagnoses."""

    def __init__(self, client: SupabaseLikeClient) -> None:
        self._client = client

    # --- 1. Doctor & Auth lookup ---

    def get_doctor_by_id(self, doctor_id: str) -> dict[str, Any] | None:
        res = (
            self._client.table("doctors")
            .select("id, auth_user_id, display_name, created_at")
            .eq("id", doctor_id)
            .limit(1)
            .execute()
        )
        rows = res.data or []
        return rows[0] if rows else None

    def get_doctor_by_auth_user_id(self, auth_user_id: str) -> dict[str, Any] | None:
        res = (
            self._client.table("doctors")
            .select("id, auth_user_id, display_name, created_at")
            .eq("auth_user_id", auth_user_id)
            .limit(1)
            .execute()
        )
        rows = res.data or []
        return rows[0] if rows else None

    def get_staff_by_auth_user_id(self, auth_user_id: str) -> dict[str, Any] | None:
        rows = (self._client.table("staff").select("id, auth_user_id, display_name, active")
                .eq("auth_user_id", auth_user_id).limit(1).execute().data or [])
        return rows[0] if rows else None

    def list_doctors_for_staff(self, staff_id: str) -> list[dict[str, Any]]:
        assignments = (self._client.table("staff_doctors").select("doctor_id")
                       .eq("staff_id", staff_id).execute().data or [])
        doctor_ids = [row["doctor_id"] for row in assignments if row.get("doctor_id")]
        if not doctor_ids:
            return []
        return (self._client.table("doctors").select("id, display_name")
                .in_("id", doctor_ids).order("display_name").execute().data or [])

    def assert_staff_assigned_to_doctor(self, staff_id: str, doctor_id: str) -> None:
        if not staff_id or not doctor_id:
            raise AccessDeniedError("Staff assignment not found.")
        rows = (self._client.table("staff_doctors").select("staff_id, doctor_id")
                .eq("staff_id", staff_id).eq("doctor_id", doctor_id).limit(1).execute().data or [])
        if not rows:
            raise AccessDeniedError("Staff is not assigned to this doctor.")
    # --- 2. Access boundary helper ---

    def assert_patient_access(self, doctor_id: str, patient_id: str) -> dict[str, Any]:
        """Kiểm tra bác sĩ có quyền với bệnh nhân (MVP: primary_doctor_id)."""
        if not doctor_id or not patient_id:
            raise AccessDeniedError("Patient not found or inaccessible.")
        res = (
            self._client.table("patients")
            .select("id, external_code, primary_doctor_id, display_name, clinical_context, created_at")
            .eq("id", patient_id)
            .limit(1)
            .execute()
        )
        rows = res.data or []
        if not rows:
            raise AccessDeniedError("Patient not found or inaccessible.")

        patient = rows[0]
        if str(patient.get("primary_doctor_id")) != str(doctor_id):
            raise AccessDeniedError(f"Doctor {doctor_id} is not authorized for patient {patient_id}.")

        return patient

    def get_patient_by_id_or_external_code(self, value: str) -> dict[str, Any] | None:
        """Resolve a patient by internal ID or demo-facing external code."""
        if not value:
            return None
        for field in ("id", "external_code"):
            result = self._client.table("patients").select(
                "id, external_code, primary_doctor_id, display_name, clinical_context, created_at"
            ).eq(field, value).limit(1).execute()
            rows = result.data or []
            if rows:
                return rows[0]
        return None

    def create_ecg_record(
        self, patient_id: str, *, record_id: str, storage_uri: str,
        sampling_rate: int, preprocessing_version: str,
    ) -> dict[str, Any]:
        """Register a privately stored ECG record for the patient's primary doctor."""
        if not patient_id or not record_id or not storage_uri.startswith("s3://"):
            raise ValueError("Patient, record ID, and private s3:// URI are required.")
        payload = {
            "id": record_id, "patient_id": patient_id, "storage_uri": storage_uri,
            "sampling_rate": int(sampling_rate), "preprocessing_version": preprocessing_version,
        }
        result = self._client.table("ecg_records").insert(payload).execute()
        rows = result.data or []
        return rows[0] if rows else payload
    # --- 3. Patients & ECG records ---

    def list_patients_for_doctor(self, doctor_id: str) -> list[dict[str, Any]]:
        res = (
            self._client.table("patients")
            .select("id, external_code, primary_doctor_id, display_name, clinical_context, created_at")
            .eq("primary_doctor_id", doctor_id)
            .order("created_at", desc=True)
            .execute()
        )
        return res.data or []

    def get_patient_context(self, doctor_id: str, patient_id: str) -> dict[str, Any]:
        # Luôn check quyền trước khi trả context
        return self.assert_patient_access(doctor_id=doctor_id, patient_id=patient_id)

    def list_ecg_records(self, doctor_id: str, patient_id: str) -> list[dict[str, Any]]:
        self.assert_patient_access(doctor_id=doctor_id, patient_id=patient_id)
        res = (
            self._client.table("ecg_records")
            .select("id, patient_id, storage_uri, sampling_rate, preprocessing_version, created_at")
            .eq("patient_id", patient_id)
            .order("created_at", desc=True)
            .execute()
        )
        return res.data or []

    def load_patient_bundle_for_doctor(
        self,
        doctor_id: str,
        patient_id: str,
        review_status: str | None = None,
        include_ecg: bool = True,
        include_diagnoses: bool = True,
    ) -> dict[str, Any]:
        """Load an authorized patient bundle with at most one query per table."""
        patient = self.assert_patient_access(doctor_id=doctor_id, patient_id=patient_id)
        ecg_records: list[dict[str, Any]] = []
        diagnoses: list[dict[str, Any]] = []
        warnings: list[str] = []

        records_loaded = False
        if include_ecg or include_diagnoses:
            record_result = (
                self._client.table("ecg_records")
                .select("id, patient_id, storage_uri, sampling_rate, preprocessing_version, created_at")
                .eq("patient_id", patient_id)
                .order("created_at", desc=True)
                .execute()
            )
            all_records = record_result.data or []
            records_loaded = True
            if include_ecg:
                ecg_records = all_records

        if include_diagnoses:
            record_ids = [record["id"] for record in all_records if record.get("id")]
            if record_ids:
                if review_status is not None and review_status not in {"pending", "accepted", "rejected"}:
                    raise ValueError(f"Invalid review_status: {review_status}")
                query = (
                    self._client.table("diagnoses")
                    .select(
                        "id, record_id, doctor_id, model_version, anomaly_score, predicted_label, "
                        "explanation_uri, plot_uri, review_status, doctor_note, reviewed_at, created_at"
                    )
                    .in_("record_id", record_ids)
                    .eq("doctor_id", doctor_id)
                    .order("created_at", desc=True)
                )
                if review_status is not None:
                    query = query.eq("review_status", review_status)
                diagnoses = query.execute().data or []
            elif review_status is not None and review_status not in {"pending", "accepted", "rejected"}:
                raise ValueError(f"Invalid review_status: {review_status}")

        if not patient.get("clinical_context"):
            warnings.append("clinical_context_missing")
        if include_ecg and not ecg_records:
            warnings.append("ecg_records_missing")
        if include_diagnoses and not diagnoses:
            warnings.append("diagnoses_missing")
        if not include_ecg:
            warnings.append("ecg_records_not_requested")
        if not include_diagnoses:
            warnings.append("diagnoses_not_requested")
        if not records_loaded and not include_ecg and not include_diagnoses:
            warnings.append("clinical_records_not_requested")

        return {
            "patient": patient,
            "ecg_records": ecg_records,
            "diagnoses": diagnoses,
            "warnings": warnings,
        }
    # --- 4. Diagnoses / Model findings & review ---

    def list_patient_diagnoses(
        self,
        doctor_id: str,
        patient_id: str,
        review_status: str | None = None,
    ) -> list[dict[str, Any]]:
        self.assert_patient_access(doctor_id=doctor_id, patient_id=patient_id)
        records = self.list_ecg_records(doctor_id=doctor_id, patient_id=patient_id)
        record_ids = [r["id"] for r in records if "id" in r]
        if not record_ids:
            return []

        query = (
            self._client.table("diagnoses")
            .select(
                "id, record_id, doctor_id, model_version, anomaly_score, predicted_label, "
                "explanation_uri, plot_uri, review_status, doctor_note, reviewed_at, created_at"
            )
            .in_("record_id", record_ids)
            .eq("doctor_id", doctor_id)
            .order("created_at", desc=True)
        )
        if review_status is not None:
            if review_status not in {"pending", "accepted", "rejected"}:
                raise ValueError(f"Invalid review_status: {review_status}")
            query = query.eq("review_status", review_status)

        res = query.execute()
        return res.data or []

    def list_doctor_diagnoses(
        self,
        doctor_id: str,
        review_status: str | None = None,
    ) -> list[dict[str, Any]]:
        """List a doctor's diagnoses and attach patient metadata for the dashboard."""
        patients = self.list_patients_for_doctor(doctor_id)
        patients_by_id = {str(patient["id"]): patient for patient in patients if patient.get("id")}
        if not patients_by_id:
            return []

        record_res = (
            self._client.table("ecg_records")
            .select("id, patient_id")
            .in_("patient_id", list(patients_by_id))
            .execute()
        )
        records = record_res.data or []
        patient_by_record_id = {
            str(record["id"]): patients_by_id[str(record["patient_id"])]
            for record in records
            if record.get("id") and str(record.get("patient_id")) in patients_by_id
        }
        record_ids = list(patient_by_record_id)
        if not record_ids:
            return []

        query = (
            self._client.table("diagnoses")
            .select(
                "id, record_id, doctor_id, model_version, anomaly_score, predicted_label, "
                "explanation_uri, plot_uri, review_status, doctor_note, reviewed_at, created_at"
            )
            .in_("record_id", record_ids)
            .eq("doctor_id", doctor_id)
            .order("created_at", desc=True)
        )
        if review_status is not None:
            if review_status not in {"pending", "accepted", "rejected"}:
                raise ValueError(f"Invalid review_status: {review_status}")
            query = query.eq("review_status", review_status)

        result = query.execute()
        diagnoses = result.data or []
        for diagnosis in diagnoses:
            diagnosis["patient"] = patient_by_record_id.get(str(diagnosis.get("record_id")), {})
        return diagnoses

    def get_diagnosis_for_doctor(self, doctor_id: str, diagnosis_id: str) -> dict[str, Any]:
        """Fetch one diagnosis only after checking both doctor and patient ownership."""
        result = (
            self._client.table("diagnoses")
            .select(
                "id, record_id, doctor_id, model_version, anomaly_score, predicted_label, "
                "explanation_uri, plot_uri, review_status, doctor_note, reviewed_at, created_at"
            )
            .eq("id", diagnosis_id)
            .eq("doctor_id", doctor_id)
            .limit(1)
            .execute()
        )
        rows = result.data or []
        if not rows:
            raise AccessDeniedError("Diagnosis not found.")

        diagnosis = rows[0]
        record_result = (
            self._client.table("ecg_records")
            .select("id, patient_id")
            .eq("id", diagnosis["record_id"])
            .limit(1)
            .execute()
        )
        records = record_result.data or []
        if not records or not records[0].get("patient_id"):
            raise AccessDeniedError("Associated ECG record not found.")
        diagnosis["patient"] = self.assert_patient_access(doctor_id, str(records[0]["patient_id"]))
        return diagnosis

    def update_diagnosis_review(
        self,
        doctor_id: str,
        diagnosis_id: str,
        review_status: str,
        doctor_note: str | None = None,
    ) -> dict[str, Any]:
        if review_status not in {"pending", "accepted", "rejected"}:
            raise ValueError(f"Invalid review_status: {review_status}")

        diag_res = (
            self._client.table("diagnoses")
            .select("id, record_id, doctor_id")
            .eq("id", diagnosis_id)
            .eq("doctor_id", doctor_id)
            .limit(1)
            .execute()
        )
        diag_rows = diag_res.data or []
        if not diag_rows:
            raise AccessDeniedError("Diagnosis not found.")

        diagnosis = diag_rows[0]
        # Đồng thời xác thực lại quyền trên patient của record đó
        rec_res = (
            self._client.table("ecg_records")
            .select("id, patient_id")
            .eq("id", diagnosis["record_id"])
            .limit(1)
            .execute()
        )
        rec_rows = rec_res.data or []
        if not rec_rows:
            raise AccessDeniedError("Associated ECG record not found.")

        patient_id = rec_rows[0].get("patient_id")
        if not patient_id:
            raise AccessDeniedError("Associated ECG record is inaccessible.")
        self.assert_patient_access(doctor_id=doctor_id, patient_id=patient_id)

        payload: dict[str, Any] = {
            "review_status": review_status,
            "reviewed_at": datetime.now(timezone.utc).isoformat() if review_status != "pending" else None,
        }
        if doctor_note is not None:
            payload["doctor_note"] = doctor_note

        upd_res = (
            self._client.table("diagnoses")
            .update(payload)
            .eq("id", diagnosis_id)
            .eq("doctor_id", doctor_id)
            .execute()
        )
        updated = upd_res.data or []
        return updated[0] if updated else {}

    def create_diagnosis(
        self, doctor_id: str, patient_id: str, record_id: str, *,
        model_version: str, anomaly_score: float, predicted_label: str,
        explanation_uri: str | None = None, plot_uri: str | None = None,
    ) -> dict[str, Any]:
        """Insert a pending model finding after confirming doctor and record access."""
        self.assert_patient_access(doctor_id=doctor_id, patient_id=patient_id)
        record_res = (
            self._client.table("ecg_records")
            .select("id, patient_id")
            .eq("id", record_id)
            .eq("patient_id", patient_id)
            .limit(1)
            .execute()
        )
        if not (record_res.data or []):
            raise AccessDeniedError("ECG record not found or inaccessible.")
        payload = {
            "record_id": record_id, "doctor_id": doctor_id,
            "model_version": model_version, "anomaly_score": float(anomaly_score),
            "predicted_label": predicted_label, "explanation_uri": explanation_uri,
            "plot_uri": plot_uri, "review_status": "pending",
        }
        result = self._client.table("diagnoses").insert(payload).execute()
        rows = result.data or []
        return rows[0] if rows else payload

