import json

import numpy as np

from src.inference.pipeline import InferenceE2E


class FakeLoader:
    repository = None

    def get_patient_records(self, doctor_id, patient_id):
        return [{"id": "r1", "storage_uri": "s3://bucket/raw.npz"}]

    def load_record(self, metadata):
        return {"signal": np.zeros(1000), "sampling_rate": 360}


class FakeModel:
    model_version = "test-model"

    def predict(self, segments):
        return {"scores": np.array([0.2, 1.0]), "labels": np.array([0, 1]),
                "threshold": 0.6, "model_version": self.model_version}


class FakeRepository:
    def __init__(self):
        self.payload = None

    def create_diagnosis(self, doctor_id, patient_id, record_id, **payload):
        self.payload = payload
        return {"id": "diagnosis-1", **payload}


def test_e2e_uploads_plot_and_persists_plot_uri_and_scaled_score(monkeypatch):
    import src.inference.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "extract_lead_signal", lambda signal, lead: np.asarray(signal))
    monkeypatch.setattr(pipeline_module, "filter_savgol", lambda signal: np.asarray(signal))
    monkeypatch.setattr(pipeline_module, "segment_beats", lambda *args, **kwargs: np.zeros((2, 360)))
    uploaded = []

    def fake_plot(signal, sampling_rate, output_path, **kwargs):
        output_path.write_bytes(b"png")
        return output_path

    monkeypatch.setattr(pipeline_module, "save_ecg_plot", fake_plot)
    monkeypatch.setattr(pipeline_module, "upload_file", lambda path, bucket, key, **kwargs: uploaded.append(key) or f"s3://{bucket}/{key}")
    artifacts = []
    repository = FakeRepository()
    flow = InferenceE2E(FakeModel(), repository=repository, s3_loader=FakeLoader(), artifact_bucket="bucket")
    flow._upload_json = lambda payload, bucket, key: artifacts.append((key, payload)) or f"s3://{bucket}/{key}"

    result = flow.infer("d1", "p1")
    diagnosis = result["results"][0]
    assert diagnosis["artifact_uris"]["plot_uri"]
    assert uploaded == ["ecg/artifacts/p1/r1/ecg.png"]
    assert repository.payload["plot_uri"].endswith("/ecg.png")
    assert diagnosis["artifact_uris"]["explanation_uri"].endswith("/explanation.json")
    assert repository.payload["explanation_uri"] == diagnosis["artifact_uris"]["explanation_uri"]
    assert repository.payload["anomaly_score"] == diagnosis["anomaly_score"]
    assert 0 <= diagnosis["anomaly_score"] <= 100
    summary = next(payload for key, payload in artifacts if key.endswith("inference.json"))
    assert summary["anomaly_score_raw"] == 1.0
    assert summary["artifact_uris"]["plot_uri"] == repository.payload["plot_uri"]
    assert summary["artifact_uris"]["explanation_uri"] == repository.payload["explanation_uri"]
    assert json.loads(json.dumps(summary))["anomaly_score_note"].endswith("not a medical probability.")
