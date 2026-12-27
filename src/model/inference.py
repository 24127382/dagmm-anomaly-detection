"""Inference adapter for trained DaGMM checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
from contextlib import nullcontext

import numpy as np
import torch
import os

from src.model.dagmm import DaGMM


class AnomalyModel:
    def __init__(self, model: DaGMM, device: str | torch.device = "cpu", threshold: float | None = None, model_version: str = "dagmm", scaler=None) -> None:
        self.model = model.to(device)
        self.device = torch.device(device)
        self.model.eval()
        self.threshold = threshold
        self.model_version = model_version
        self.scaler = scaler

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, device: str | torch.device = "cpu", threshold: float | None = None, model_version: str | None = None):
        source = str(path)
        if source.startswith("s3://"):
            from src.storage.s3 import cached_s3_file
            cache_context = cached_s3_file(source)
        else:
            cache_context = nullcontext(Path(path))
        with cache_context as checkpoint_path:
            checkpoint_path = Path(checkpoint_path)
            if not checkpoint_path.is_file() or checkpoint_path.stat().st_size <= 0:
                raise ValueError(f"DAGMM checkpoint is missing or empty: {checkpoint_path}")
            try:
                checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            except Exception as exc:
                raise ValueError(f"Could not read DAGMM checkpoint {checkpoint_path}: {type(exc).__name__}: {exc}") from exc
            if not isinstance(checkpoint, Mapping):
                raise ValueError(
                    f"Unsupported DAGMM checkpoint format in {checkpoint_path}: expected a mapping, "
                    f"got {type(checkpoint).__name__}."
                )

            scaler = checkpoint.get("scaler")
            state = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
            if state is None and "model" in checkpoint:
                nested = checkpoint["model"]
                state = nested.state_dict() if hasattr(nested, "state_dict") else nested
            if state is None:
                state = checkpoint
            if not isinstance(state, Mapping):
                raise ValueError(
                    f"Unsupported DAGMM checkpoint format in {checkpoint_path}: expected model_state_dict, "
                    f"state_dict, or a tensor mapping; found keys {list(checkpoint.keys())}."
                )
            if scaler is not None and not callable(getattr(scaler, "transform", None)):
                raise ValueError("DAGMM checkpoint includes a scaler without a callable transform() method.")

            required = ("encoder.0.weight", "encoder.6.weight", "estimation.3.weight", "phi", "mu", "cov")
            missing = [key for key in required if key not in state]
            if missing:
                raise ValueError(
                    f"DAGMM checkpoint {checkpoint_path} is missing required keys {missing}; "
                    f"available keys include {list(state.keys())[:20]}. Expected a complete fitted DaGMM state_dict."
                )
            try:
                input_dim = int(checkpoint.get("input_dim", state["encoder.0.weight"].shape[1]))
                n_gmm = int(checkpoint.get("n_gmm", state["estimation.3.weight"].shape[0]))
                latent_dim = int(checkpoint.get("latent_dim", state["encoder.6.weight"].shape[0] + 2))
                model = DaGMM(input_dim=input_dim, n_gmm=n_gmm, latent_dim=latent_dim)
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid DAGMM architecture metadata in {checkpoint_path}: {exc}") from exc

            expected = model.state_dict()
            missing_model_keys = [key for key in expected if key not in state]
            unexpected_keys = [key for key in state if key not in expected]
            shape_errors = []
            for key in expected.keys() & state.keys():
                if not hasattr(state[key], "shape"):
                    shape_errors.append(f"{key}: expected tensor, got {type(state[key]).__name__}")
                elif tuple(state[key].shape) != tuple(expected[key].shape):
                    shape_errors.append(
                        f"{key}: checkpoint {tuple(state[key].shape)} != model {tuple(expected[key].shape)}"
                    )
            if shape_errors or missing_model_keys or unexpected_keys:
                raise ValueError(
                    f"DAGMM checkpoint structure mismatch in {checkpoint_path}: "
                    f"shape errors={shape_errors}; missing keys={missing_model_keys}; unexpected keys={unexpected_keys}."
                )
            try:
                model.load_state_dict(state, strict=True)
            except RuntimeError as exc:
                raise ValueError(f"Could not load DAGMM weights from {checkpoint_path}: {exc}") from exc
            version = model_version or checkpoint.get("model_version") or checkpoint_path.stem
            return cls(model, device=device, threshold=threshold, model_version=str(version), scaler=scaler)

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
        values = np.asarray(segments, dtype=np.float32)
        if self.scaler is not None:
            values = np.asarray(self.scaler.transform(values), dtype=np.float32)
        x = torch.as_tensor(values, dtype=torch.float32, device=self.device)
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
