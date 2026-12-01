"""Run inference for a patient whose ECG records are registered in Supabase."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("doctor_id")
    parser.add_argument("patient_id")
    parser.add_argument("--record-id")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts/dagmm_ecg_model.pth")
    parser.add_argument("--no-persist", action="store_true", help="Run inference without uploading artifacts or writing diagnoses")
    args = parser.parse_args()

    from supabase import create_client
    from src.data.s3_loader import S3ECGLoader
    from src.inference.explainer import Explainer
    from src.inference.pipeline import InferenceE2E
    from src.model.inference import AnomalyModel
    from src.repository.clinical_repository import ClinicalRepository
    from src.storage.s3 import create_s3_client

    url = os.getenv("SUPABASE_URL") or os.getenv("SUPABASE_PROJECT_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_SECRET_KEY")
    if not url or not key:
        raise RuntimeError("Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in .env")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    repository = ClinicalRepository(create_client(url, key))
    s3 = create_s3_client()
    model = AnomalyModel.from_checkpoint(args.checkpoint, device="cuda" if __import__("torch").cuda.is_available() else "cpu")
    explainer = Explainer(model, method="shap", max_samples=2)
    loader = S3ECGLoader(repository, s3_client=s3)
    pipeline = InferenceE2E(model, repository=repository, s3_loader=loader, explainer=explainer, s3_client=s3, artifact_bucket=os.getenv("S3_BUCKET"))
    print(pipeline.infer(args.doctor_id, args.patient_id, record_id=args.record_id, persist=not args.no_persist))


if __name__ == "__main__":
    main()

