from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, savgol_filter


def extract_lead_signal(signal: np.ndarray, lead_index: int = 0) -> np.ndarray:
    """Chuyển mảng tín hiệu WFDB (N,) hoặc (N, leads) về chuỗi 1D theo lead."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim == 2:
        if not 0 <= lead_index < arr.shape[1]:
            raise IndexError(f"lead_index {lead_index} outside {arr.shape[1]} available leads")
        return arr[:, lead_index]
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D or 2D ECG signal; got shape {arr.shape}")
    return arr


def filter_savgol(
    signal_1d: np.ndarray,
    window_length: int = 15,
    polyorder: int = 3,
) -> np.ndarray:
    """Lọc làm mượt tín hiệu ECG bằng Savitzky-Golay (giữ đỉnh R)."""
    x = np.asarray(signal_1d, dtype=np.float32).reshape(-1)
    if window_length < 3 or polyorder < 0:
        raise ValueError("window_length must be >= 3 and polyorder must be nonnegative")
    if window_length % 2 == 0:
        window_length += 1
    if window_length > len(x):
        window_length = len(x) if len(x) % 2 else len(x) - 1
    if window_length < 3 or polyorder >= window_length:
        return x.copy()
    return savgol_filter(x, window_length=window_length, polyorder=polyorder).astype(np.float32)


def detect_r_peaks(cleaned_signal: np.ndarray, sampling_rate: int = 360) -> np.ndarray:
    """Dò vị trí đỉnh R cơ bản từ tín hiệu đã lọc khi chạy inference."""
    min_distance = max(1, int(0.25 * sampling_rate))  # tối thiểu ~250ms giữa 2 nhịp
    prominence = max(1e-5, float(np.std(cleaned_signal)) * 0.5)
    peaks, _ = find_peaks(cleaned_signal, distance=min_distance, prominence=prominence)
    return peaks


def segment_beats(
    cleaned_signal: np.ndarray,
    sampling_rate: int = 360,
    pre_peak: int = 100,
    post_peak: int = 260,
    normalize_zscore: bool = True,
) -> np.ndarray:
    """Cắt từng nhịp quanh đỉnh R (mặc định 100 + 260 = 360 mẫu) và trả về mảng (num_beats, seg_len)."""
    peaks = detect_r_peaks(cleaned_signal, sampling_rate=sampling_rate)
    segments: list[np.ndarray] = []

    for peak in peaks:
        start = int(peak) - pre_peak
        end = int(peak) + post_peak
        if start >= 0 and end <= len(cleaned_signal):
            beat = cleaned_signal[start:end].astype(np.float32)
            if normalize_zscore:
                beat = (beat - np.mean(beat)) / (np.std(beat) + 1e-8)
            segments.append(beat)

    if not segments:
        return np.empty((0, pre_peak + post_peak), dtype=np.float32)
    return np.stack(segments, axis=0)