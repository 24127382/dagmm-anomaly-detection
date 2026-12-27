"""Shared construction for the ECG inference pipeline."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def get_inference(repository):
    import torch
    from src.data.s3_loader import S3ECGLoader
    from src.inference.explainer import Explainer
    from src.inference.pipeline import InferenceE2E
    from src.model.inference import AnomalyModel
    from src.storage.s3 import create_s3_client

    checkpoint_uri = os.getenv("DAGMM_CHECKPOINT_S3_URI", "").strip()
    checkpoint = checkpoint_uri or os.getenv("ECG_MODEL_CHECKPOINT") or os.getenv(
        "MODEL_PATH", str(ROOT / "artifacts/dagmm_ecg_model.pth")
    )
    if not str(checkpoint).startswith("s3://") and not Path(checkpoint).is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {checkpoint}")
    s3_client = create_s3_client()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AnomalyModel.from_checkpoint(checkpoint, device=device)
    return InferenceE2E(
        model, device=device, repository=repository,
        s3_loader=S3ECGLoader(repository, s3_client=s3_client),
        explainer=Explainer(model, method="shap", max_samples=2),
        s3_client=s3_client, artifact_bucket=os.getenv("S3_BUCKET"),
    )
