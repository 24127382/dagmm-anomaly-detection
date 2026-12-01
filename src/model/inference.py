"""Inference adapter for trained DaGMM checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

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

    def predict(self, segments: np.ndarray) -> dict[str, Any]:
        scores = self.predict_scores(segments)
        threshold = float(self.threshold) if self.threshold is not None else float(np.median(scores))
        labels = (scores >= threshold).astype(np.int64)
        return {"scores": scores, "labels": labels, "threshold": threshold, "model_version": self.model_version}
