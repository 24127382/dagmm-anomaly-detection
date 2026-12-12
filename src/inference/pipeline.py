"""End-to-end private ECG inference pipeline."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from src.data.preprocessing import extract_lead_signal, filter_savgol, segment_beats
from src.storage.s3 import create_s3_client, upload_file
from src.inference.plotting import save_ecg_plot
from src.inference.scoring import scale_anomaly_score


class InferenceE2E:
    def __init__(self, model, device="cpu", repository=None, s3_loader=None, explainer=None, *, s3_client=None, artifact_bucket: str | None = None, lead_index: int = 0, pre_peak: int = 100, post_peak: int = 260, max_explanations: int = 2):
        self.model = model
        self.device = device
        self.repository = repository or getattr(s3_loader, "repository", None)
        self.s3_loader = s3_loader
        self.explainer = explainer
        self.s3_client = s3_client
        self.artifact_bucket = artifact_bucket
        self.lead_index = lead_index
        self.pre_peak = pre_peak
        self.post_peak = post_peak
        self.max_explanations = max_explanations

    def _upload_json(self, payload: dict, bucket: str, key: str) -> str:
        client = self.s3_client or create_s3_client()
        with tempfile.TemporaryDirectory(prefix="ecg-inference-artifact-") as tmp:
            path = Path(tmp) / "artifact.json"
            path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            return upload_file(path, bucket, key, client=client)

    def infer(self, doctor_id: str, patient_id: str, *, record_id: str | None = None, persist: bool = True, artifact_bucket: str | None = None) -> dict[str, Any]:
        if self.s3_loader is None:
            raise ValueError("s3_loader is required")
        if self.repository is None:
            raise ValueError("repository is required")
        records = self.s3_loader.get_patient_records(doctor_id, patient_id)
        if record_id is not None:
            records = [row for row in records if str(row.get("id")) == str(record_id)]
        if not records:
            raise ValueError("No accessible ECG record found for patient")

        results = []
        bucket = artifact_bucket or self.artifact_bucket
        model_version = getattr(self.model, "model_version", type(self.model).__name__)
        for metadata in records:
            loaded = self.s3_loader.load_record(metadata)
            signal = extract_lead_signal(loaded["signal"], self.lead_index)
            filtered = filter_savgol(signal)
            segments = segment_beats(filtered, sampling_rate=int(loaded.get("sampling_rate", 360)), pre_peak=self.pre_peak, post_peak=self.post_peak)
            if not len(segments):
                raise ValueError(f"No complete beats detected for ECG record {metadata.get('id')}")
            prediction = self.model.predict(segments)
            scores = np.asarray(prediction["scores"], dtype=float).reshape(-1)
            labels = np.asarray(prediction["labels"]).reshape(-1)
            best_idx = int(np.argmax(scores))
            selected = np.argsort(scores)[-self.max_explanations:][::-1].tolist()
            explanation = (self.explainer.explain(segments, scores, indices=selected) if self.explainer else {"method": "none", "segments": []})
            top_label = int(labels[best_idx])
            record_key = str(metadata.get("id", patient_id))
            score_info = scale_anomaly_score(float(scores[best_idx]))
            plot_uri = None
            base_result = {
                "patient_id": patient_id, "record_id": metadata.get("id"), "storage_uri": metadata.get("storage_uri"),
                "sampling_rate": int(loaded.get("sampling_rate", 360)), "num_segments": int(len(segments)),
                "anomaly_score": score_info["score"], "anomaly_score_raw": float(scores[best_idx]),
                "anomaly_score_scale": score_info["scale"], "anomaly_score_severity": score_info["severity"],
                "anomaly_score_note": "Model anomaly score (0-100), not a medical probability.",
                "predicted_label": "anomaly" if top_label else "normal",
                "predicted_label_id": top_label, "threshold": float(prediction["threshold"]),
                "model_version": prediction.get("model_version", model_version), "explanation": explanation,
                "review_status": "pending", "artifact_uris": {},
            }
            if bucket:
                explanation_uri = self._upload_json(explanation, bucket, f"ecg/artifacts/{patient_id}/{record_key}/explanation.json")
                with tempfile.TemporaryDirectory(prefix="ecg-inference-plot-") as tmp:
                    plot_path = save_ecg_plot(filtered, int(loaded.get("sampling_rate", 360)),
                                              Path(tmp) / "ecg.png", title=f"ECG record {record_key}")
                    plot_uri = upload_file(plot_path, bucket, f"ecg/artifacts/{patient_id}/{record_key}/ecg.png",
                                           client=self.s3_client or create_s3_client(), content_type="image/png")
                summary_key = f"ecg/artifacts/{patient_id}/{record_key}/inference.json"
                base_result["artifact_uris"] = {
                    "explanation_uri": explanation_uri,
                    "plot_uri": plot_uri,
                    "result_uri": f"s3://{bucket}/{summary_key}",
                }
                summary_uri = self._upload_json(base_result, bucket, summary_key)
                base_result["artifact_uris"]["result_uri"] = summary_uri
            if persist:
                if not bucket:
                    raise ValueError("artifact_bucket is required to upload diagnosis artifacts")
                diagnosis = self.repository.create_diagnosis(
                    doctor_id, patient_id, str(metadata["id"]),
                    model_version=str(base_result["model_version"]), anomaly_score=base_result["anomaly_score"],
                    predicted_label=base_result["predicted_label"], explanation_uri=base_result["artifact_uris"].get("explanation_uri"),
                    plot_uri=base_result["artifact_uris"].get("plot_uri"),
                )
                base_result["diagnosis"] = diagnosis
            results.append(base_result)
        return {"patient_id": patient_id, "results": results}

