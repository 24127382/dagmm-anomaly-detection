"""Inference adapter for trained DaGMM checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import os

from src.model.dagmm import DaGMM


class AnomalyModel:
    def __init__(self, model: DaGMM, device: str | torch.device = "cpu", threshold: float | None = None, model_version: str = "dagmm") -> None:
        self.model = model.to(device)
        self.device = torch.device(device)
        self.model.eval()
        self.threshold = threshold
        self.model_version = model_version

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, device: str | torch.device = "cpu", threshold: float | None = None, model_version: str | None = None):
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        input_dim = int(checkpoint.get("input_dim", state["encoder.0.weight"].shape[1]))
        n_gmm = int(checkpoint.get("n_gmm", state.get("phi", torch.empty(2)).numel()))
        latent_dim = int(checkpoint.get("latent_dim", state["encoder.6.weight"].shape[0]))
        model = DaGMM(input_dim=input_dim, n_gmm=n_gmm, latent_dim=latent_dim)
        model.load_state_dict(state, strict=True)  # phi/mu/cov are buffers in checkpoints.
        return cls(model, device=device, threshold=threshold, model_version=model_version or Path(path).stem)

    @classmethod
    def from_huggingface(cls, repo_id: str, *, filename: str = "dagmm_ecg_model.pth",
                         local_path: str | Path | None = None, cache_dir: str | None = None,
                         token: str | None = None, device: str | torch.device = "cpu",
                         threshold: float | None = None, model_version: str | None = None):
        """Load a DaGMM checkpoint from a local file/directory or HF Hub repository."""
        candidate = Path(local_path) if local_path else None
        if candidate and candidate.is_dir():
            candidate = candidate / filename
        if candidate and candidate.is_file():
            checkpoint_path = candidate
        else:
            try:
                from huggingface_hub import hf_hub_download
                checkpoint_path = Path(hf_hub_download(
                    repo_id=repo_id, filename=filename,
                    cache_dir=cache_dir or os.getenv("HF_CACHE_DIR") or os.getenv("HF_HOME"),
                    token=token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN"),
                ))
            except Exception as exc:
                if candidate:
                    raise FileNotFoundError(f"Local checkpoint {candidate} unavailable and HF download failed: {exc}") from exc
                raise RuntimeError(f"Could not load checkpoint {filename!r} from Hugging Face repo {repo_id!r}: {exc}") from exc
        return cls.from_checkpoint(checkpoint_path, device=device, threshold=threshold,
                                   model_version=model_version or repo_id)

    @torch.inference_mode()
    def predict_scores(self, segments: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(np.asarray(segments), dtype=torch.float32, device=self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim != 2 or x.shape[1] != self.model.encoder[0].in_features:
            raise ValueError(f"Expected segments shaped (n, {self.model.encoder[0].in_features}), got {tuple(x.shape)}")
        _, _, z, _ = self.model(x)
        if not torch.isfinite(self.model.cov).all() or not torch.any(self.model.phi > 0):
            raise RuntimeError("Checkpoint has no fitted GMM buffers (phi/mu/cov)")
        energy, _ = self.model.compute_energy(z, size_average=False)
        return energy.detach().cpu().numpy().astype(np.float64).reshape(-1)

    def predict(self, segments: np.ndarray, *, personal_scores: np.ndarray | None = None,
                personal_weight: float | None = None) -> dict[str, Any]:
        scores = self.predict_scores(segments)
        weight = float(personal_weight if personal_weight is not None else os.getenv("PERSONALIZE_WEIGHT", "0.2"))
        if not 0.0 <= weight <= 1.0:
            raise ValueError("personal_weight must be between 0 and 1")
        # Personal profiles are optional: absent or malformed weights safely use DAGMM only.
        if personal_scores is not None and len(personal_scores) == len(scores) and len(scores):
            personal = np.asarray(personal_scores, dtype=float).reshape(-1)
            if np.isfinite(personal).all():
                def unit_interval(values):
                    low, high = float(np.min(values)), float(np.max(values))
                    return np.zeros_like(values) if high == low else (values - low) / (high - low)
                scores = (1.0 - weight) * unit_interval(scores) + weight * unit_interval(personal)
                scores = scores.astype(np.float64)
            else:
                weight = 0.0
        else:
            weight = 0.0
        threshold = float(self.threshold) if self.threshold is not None else float(np.median(scores))
        labels = (scores >= threshold).astype(np.int64)
        return {"scores": scores, "labels": labels, "threshold": threshold,
                "model_version": self.model_version, "personalize_weight_used": weight}
