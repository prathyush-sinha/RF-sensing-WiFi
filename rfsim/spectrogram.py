"""Time-frequency analysis of the received signal power (Sec. 4.2.4)."""

import numpy as np


def remove_low_freq(x: np.ndarray, w: int) -> np.ndarray:
    """Subtract a w-sample moving average (MATLAB conv(...,'same') alignment)."""
    k = np.ones(w) / w
    full = np.convolve(x, k, mode="full")
    start = int(np.ceil((w - 1) / 2))
    return x - full[start:start + len(x)]


def spectrogram(x: np.ndarray, fs: float, window: int, freqs: np.ndarray):
    """|STFT| at the given frequencies, hop of 1 sample, symmetric Hamming window.

    Matches MATLAB ``spectrogram(x, window, window-1, freqs, fs)``.
    Returns (S (F, K), freqs (F,), times (K,)).
    """
    x = np.asarray(x, float)
    n = np.arange(window)
    w = np.hamming(window)
    kernel = w[:, None] * np.exp(-2j * np.pi * np.outer(n, freqs) / fs)    # (window, F)
    frames = np.lib.stride_tricks.sliding_window_view(x, window)          # (K, window)
    S = np.abs(frames @ kernel).T
    times = (np.arange(frames.shape[0]) + window / 2) / fs
    return S, np.asarray(freqs, float), times


def power_spectrogram(rs: np.ndarray, ts: float, window_s=0.4, lowfreq_s=0.15, freqs=None):
    """Spectrogram of |r(t)|^2 after removing the slow (DC) part, as in the paper."""
    if freqs is None:
        freqs = np.arange(1, 101, dtype=float)
    p = np.abs(rs) ** 2
    p = remove_low_freq(p, int(round(lowfreq_s / ts)))
    return spectrogram(p, 1.0 / ts, int(np.floor(window_s / ts + 1e-9)), freqs)


def quantile_curve(S: np.ndarray, freqs: np.ndarray, q: float) -> np.ndarray:
    """Eq. 6: lowest frequency where the cumulative energy reaches fraction q."""
    c = np.cumsum(S, axis=0)
    c = c / np.maximum(c[-1], 1e-30)
    idx = np.argmax(c >= q, axis=0)
    return np.asarray(freqs)[idx]
