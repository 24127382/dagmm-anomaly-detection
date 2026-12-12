"""Private, self-contained ECG plot generation helpers."""
from __future__ import annotations

from pathlib import Path
import os

import numpy as np


def save_ecg_plot(signal: np.ndarray, sampling_rate: int, output_path: str | Path, *, title: str = "ECG signal", max_points: int | None = None) -> Path:
    """Save a compact PNG plot without changing or exporting the source signal."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = np.asarray(signal, dtype=float).reshape(-1)
    if not len(values):
        raise ValueError("ECG signal is empty")
    max_points = max_points or int(os.getenv("ECG_PLOT_MAX_POINTS", "12000"))
    dpi = int(os.getenv("ECG_PLOT_DPI", "140"))
    stride = max(1, int(np.ceil(len(values) / max_points)))
    times = np.arange(0, len(values), stride, dtype=float) / max(1, int(sampling_rate))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(12, 3.5), constrained_layout=True)
    axis.plot(times, values[::stride], linewidth=0.8, color="#176B87")
    axis.set(title=title, xlabel="Time (seconds)", ylabel="Signal amplitude")
    axis.grid(True, alpha=0.25)
    fig.savefig(output, format="png", dpi=dpi)
    plt.close(fig)
    return output
