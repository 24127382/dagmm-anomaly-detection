"""Small, JSON-friendly explanations for selected ECG beats."""
from __future__ import annotations

import numpy as np


class Explainer:
    def __init__(self, model, method: str = "shap", *, max_samples: int = 2, background=None, random_state: int = 0):
        if method not in {"shap", "lime", "summary"}:
            raise ValueError(f"Unsupported explanation method: {method}")
        self.model = model
        self.method = method
        self.max_samples = max(1, int(max_samples))
        self.background = None if background is None else np.asarray(background, dtype=np.float32)
        self.random_state = random_state

    def explain(self, segments: np.ndarray, scores: np.ndarray, indices=None) -> dict:
        x = np.asarray(segments, dtype=np.float32)
        values = np.asarray(scores, dtype=float).reshape(-1)
        if x.ndim != 2 or len(x) != len(values):
            raise ValueError("segments and scores must have matching batch dimensions")
        chosen = list(indices) if indices is not None else np.argsort(values)[-self.max_samples:][::-1].tolist()
        chosen = chosen[:self.max_samples]
        artifacts = []
        for idx in chosen:
            item = {"segment_index": int(idx), "anomaly_score": float(values[idx])}
            try:
                if self.method == "shap":
                    import shap
                    bg = self.background if self.background is not None else x[[idx]]
                    explainer = shap.KernelExplainer(lambda batch: self.model.predict_scores(batch), bg)
                    raw = np.asarray(explainer.shap_values(x[[idx]], nsamples=min(64, x.shape[1] + 1))).reshape(-1)
                    item["method"] = "shap"
                    item["feature_importance"] = raw.tolist()
                elif self.method == "lime":
                    from lime.lime_tabular import LimeTabularExplainer
                    bg = self.background if self.background is not None else x
                    lime = LimeTabularExplainer(bg, mode="regression", feature_names=[f"sample_{i}" for i in range(x.shape[1])], random_state=self.random_state)
                    exp = lime.explain_instance(x[idx], lambda batch: self.model.predict_scores(np.asarray(batch)), num_features=min(12, x.shape[1]), num_samples=128)
                    item["method"] = "lime"
                    item["feature_weights"] = [[int(f), float(w)] for f, w in exp.as_map().get(0, [])]
                else:
                    item["method"] = "summary"
                    item["feature_importance"] = []
                    item["note"] = "Optional SHAP/LIME dependency unavailable or explanation failed."
            except Exception as exc:
                item["method"] = "summary"
                item["feature_importance"] = []
                item["note"] = f"{type(exc).__name__}: {exc}"
            artifacts.append(item)
        return {"method": self.method, "segments": artifacts}
