"""Compatibility facade for model loading and inference helpers."""
from src.model.inference import AnomalyModel


def load_model(*, checkpoint=None, hf_repo_id=None, hf_filename="dagmm_ecg_model.pth", **kwargs):
    """Load from local checkpoint when supplied, otherwise resolve a Hugging Face checkpoint."""
    if checkpoint:
        return AnomalyModel.from_checkpoint(checkpoint, **kwargs)
    if hf_repo_id:
        return AnomalyModel.from_huggingface(hf_repo_id, filename=hf_filename, **kwargs)
    raise ValueError("Provide checkpoint or hf_repo_id")


__all__ = ["AnomalyModel", "load_model"]
