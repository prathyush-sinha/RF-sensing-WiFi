"""The paper's 33 hand-made features for one repetition (Sec. 4.2.4).

For each link and for the 0.5 and 0.7 quantile curves (Eq. 6):
a 5-bin histogram of the quantile values over the repetition,
with bins [1, 10], (10, 20], (20, 30], (30, 40] and (40, 100] Hz -> 3 x 2 x 5 = 30.
For link 3 (z) and each quantile: 1 if the maximum quantile value in the first half
and in the second half of the repetition differ by more than 10 Hz -> 2.
The duration of the repetition (s) -> 1. Total: 33.

The paper does not say if the difference is signed. We use the absolute value.
"""

import numpy as np

from .spectrogram import quantile_curve

QUANTILES = (0.5, 0.7)
BIN_EDGES = (1.0, 10.0, 20.0, 30.0, 40.0, 100.0)
ASYM_LINK = 2
ASYM_HZ = 10.0


def feature_names(links=("x", "y", "z")) -> list:
    names = [f"{l}_q{int(q * 100)}_bin{b}" for l in links for q in QUANTILES for b in range(len(BIN_EDGES) - 1)]
    names += [f"{links[ASYM_LINK]}_q{int(q * 100)}_asym" for q in QUANTILES]
    return names + ["duration_s"]


def quantile_histogram(qc: np.ndarray) -> np.ndarray:
    """Counts of quantile values in the paper's 5 bins (first bin closed on both sides)."""
    e = BIN_EDGES
    counts = [np.sum((qc >= e[0]) & (qc <= e[1]))]
    counts += [np.sum((qc > a) & (qc <= b)) for a, b in zip(e[1:-1], e[2:])]
    return np.asarray(counts, float)


def asymmetry_bit(qc: np.ndarray, threshold: float = ASYM_HZ) -> float:
    h = len(qc) // 2
    if h == 0:
        return 0.0
    return float(abs(qc[:h].max() - qc[h:].max()) > threshold)


def paper_features(sp: np.ndarray, freqs: np.ndarray, fs: float) -> np.ndarray:
    """33 features from the link spectrograms (L=3, F, K) of one repetition."""
    sp = np.asarray(sp, float)
    if sp.shape[0] != 3:
        raise ValueError("the paper's features need exactly 3 links")
    hist, asym = [], []
    for li in range(3):
        for q in QUANTILES:
            qc = quantile_curve(sp[li], freqs, q)
            hist.append(quantile_histogram(qc))
            if li == ASYM_LINK:
                asym.append(asymmetry_bit(qc))
    return np.concatenate([np.concatenate(hist), asym, [sp.shape[-1] / fs]])


def slice_columns(times: np.ndarray, t0: float, t1: float) -> slice:
    """Spectrogram columns whose centre time lies in [t0, t1]."""
    a = int(np.searchsorted(times, t0, side="left"))
    b = int(np.searchsorted(times, t1, side="right"))
    return slice(a, b)
