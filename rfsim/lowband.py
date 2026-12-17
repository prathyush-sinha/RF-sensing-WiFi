"""Low-band motion spectrograms: the same processing for real CSI amplitude and simulated |r(t)|.

Why: MM-Fi's router averages its 1000 Hz CSI down to about 100 Hz in firmware, and the real
amplitude above a few Hz is mostly noise. The body movement shows up as slow changes of the
amplitude (0.3 to about 5 Hz). So both domains are reduced to that band:

1. remove the mean, band-pass 0.3-20 Hz (4th-order Butterworth, zero phase);
2. if there are several streams per link (114 subcarriers per receive antenna), keep the first
   principal component (the direction with the most motion energy, as in CARM);
3. spectrogram with a 1 s Hamming window, 0.5-20 Hz in 0.5 Hz steps.

A simulated link has one stream, so step 2 does nothing there.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .spectrogram import spectrogram

BAND_HZ = (0.3, 20.0)
WINDOW_S = 1.0
FREQS = np.arange(0.5, 20.01, 0.5)


def motion_stream(x: np.ndarray, fs: float, band=BAND_HZ) -> np.ndarray:
    """(T,) or (T, C) amplitude -> one band-passed stream (T,): first principal component."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    sos = butter(4, band, btype="band", fs=fs, output="sos")
    xf = sosfiltfilt(sos, x - x.mean(axis=0), axis=0)
    if xf.shape[1] == 1:
        return xf[:, 0]
    u, s, _ = np.linalg.svd(xf, full_matrices=False)
    return u[:, 0] * s[0]


HF_CUT_HZ = 12.0


def hf_fraction(x: np.ndarray, fs: float, cut=HF_CUT_HZ) -> float:
    """Share of a band-passed stream's variance above ``cut`` Hz (little motion there: mostly noise)."""
    hp = butter(4, cut, btype="high", fs=fs, output="sos")
    return float(np.var(sosfiltfilt(hp, x)) / max(np.var(x), 1e-30))


def add_noise(x: np.ndarray, fs: float, target_frac: float, rng) -> np.ndarray:
    """Add band-passed white noise to a band-passed stream until its high-band share is ``target_frac``.

    Simulated signals have no receiver noise, so they look cleaner than real CSI. The target share
    is drawn from real recordings (no labels needed). Nothing is added if ``x`` is already as noisy.
    """
    w = motion_stream(rng.standard_normal(len(x)), fs)
    fw, fx = hf_fraction(w, fs), hf_fraction(x, fs)
    if target_frac <= fx or target_frac >= fw:
        return x
    px, pw = np.var(x), np.var(w)
    pn = (target_frac - fx) * px / (fw - target_frac)    # noise power that gives the target share
    return x + w * np.sqrt(pn / pw)


def lowband_spectrograms(streams, fs: float, window_s=WINDOW_S, freqs=FREQS, noise_fracs=None, rng=None):
    """streams: list (one per link) of (T,) or (T, C) arrays -> sp (links, F, K), F, T.

    ``noise_fracs``: optional target high-band noise share per link (see ``add_noise``).
    """
    out = []
    for i, x in enumerate(streams):
        m = motion_stream(x, fs)
        if noise_fracs is not None:
            m = add_noise(m, fs, noise_fracs[i], rng)
        S, F, T = spectrogram(m, fs, int(round(window_s * fs)), freqs)
        out.append(S)
    return np.stack(out), F, T
