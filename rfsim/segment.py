"""Split a recording into single repetitions (Sec. 4.2.1 of the paper).

Two sources of timing are supported:

* ``mesh_repetitions``: from the mesh sequence of a training video. The paper uses
  the autocorrelation of the person's bounding box; here the 3-D box of the mesh.
* ``rf_repetitions``: from the WiFi spectrograms alone, for test data with no video.
  The paper cuts real WiFi at "the brief resting periods between two consecutive
  repetitions"; here the rest periods are the valleys of the motion energy.

Both return a list of ``(t_start, t_end)`` in seconds and the period in seconds.
"""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from .align_general import body_extent_signal, estimate_period_frames
from .alignment import autocorr


def _rest_points(signal: np.ndarray, period: float) -> np.ndarray:
    """Indices of the extreme points where the body rests between repetitions.

    A repetition starts and ends in the same rest pose. Both the maxima and the minima
    of the signal repeat once per period; the rest pose is the extreme where the signal
    changes the least (the body stays there for a short time).
    """
    s = uniform_filter1d(np.asarray(signal, float), max(1, int(round(period / 8))))
    speed = np.abs(np.gradient(s))
    w = max(1, int(round(period / 6)))
    best, best_score = np.array([], int), np.inf
    for sign in (1.0, -1.0):
        pk, _ = find_peaks(sign * s, distance=max(1, int(0.6 * period)))
        if len(pk) < 2:
            continue
        score = np.mean([speed[max(0, p - w):p + w + 1].mean() for p in pk])
        if score < best_score:
            best, best_score = pk, score
    return best


def _pairs(points: np.ndarray, period: float, lo=0.5, hi=1.6) -> list:
    """Consecutive rest points that are about one period apart."""
    return [(int(a), int(b)) for a, b in zip(points[:-1], points[1:]) if lo * period <= b - a <= hi * period]


def mesh_repetitions(t: np.ndarray, verts: np.ndarray, min_period_s: float = 0.6):
    """Repetitions of a mesh or keypoint sequence (T, N, 3). Returns (list of (t0, t1) s, period s).

    ``min_period_s`` sets the smallest spacing of autocorrelation peaks (the paper's
    25 frames at 30 fps is about 0.83 s). If no period is found, the whole sequence
    is one repetition.
    """
    t = np.asarray(t, float)
    sig = body_extent_signal(verts)
    fps = 1.0 / float(np.median(np.diff(t)))
    period = estimate_period_frames(sig, min_distance=max(1, int(round(min_period_s * fps)) - 1))
    if not np.isfinite(period) or period < 2:
        return [(float(t[0]), float(t[-1]))], float("nan")
    reps = _pairs(_rest_points(sig, period), period)
    dt = float(np.median(np.diff(t)))
    if not reps:
        return [(float(t[0]), float(t[-1]))], period * dt
    return [(float(t[a]), float(t[b])) for a, b in reps], period * dt


def motion_energy(sp: np.ndarray) -> np.ndarray:
    """Motion energy over time from link spectrograms (L, F, K); each link scaled to median 1."""
    sp = np.asarray(sp, float)
    e = sp.sum(axis=1)                                           # (L, K)
    e = e / np.maximum(np.median(e, axis=1, keepdims=True), 1e-30)
    return e.sum(axis=0)


def energy_period(energy: np.ndarray, fs: float, min_s=0.8, max_s=8.0) -> float:
    """Period (s) of the motion energy: first strong autocorrelation peak in [min_s, max_s]."""
    step = max(1, int(round(fs / 20)))                          # work at about 20 Hz
    e = energy[::step]
    f = fs / step
    n_lags = min(len(e) - 2, int(max_s * f))
    if n_lags <= int(min_s * f):
        return float("nan")
    acf = autocorr(e, n_lags)
    lo = int(min_s * f)
    pk, _ = find_peaks(acf[lo:])
    if len(pk) == 0:
        return float("nan")
    best = pk[np.argmax(acf[lo:][pk])]
    return (best + lo) / f


def rf_repetitions(sp: np.ndarray, times: np.ndarray, fs: float, period_s: float = None):
    """Repetitions from spectrograms alone (no video). Returns (list of (t0, t1) s, period s).

    Limitation: when a repetition holds two motion bursts with a pause between them
    (e.g. down, pause, up), the energy can repeat twice per repetition. Pass
    ``period_s`` when it is known.
    """
    e = motion_energy(sp)
    if period_s is None:
        period_s = energy_period(e, fs)
    if not np.isfinite(period_s):
        return [(float(times[0]), float(times[-1]))], float("nan")
    period = period_s * fs
    s = uniform_filter1d(e, max(1, int(round(0.1 * fs))))
    valleys, _ = find_peaks(-s, distance=max(1, int(0.6 * period)))
    reps = _pairs(valleys, period)
    if not reps:
        return [(float(times[0]), float(times[-1]))], period_s
    return [(float(times[a]), float(times[b])) for a, b in reps], period_s


def boundaries(reps) -> np.ndarray:
    """Sorted unique start/end times of a list of (t0, t1) repetitions."""
    return np.unique(np.asarray(reps, float).ravel()) if len(reps) else np.array([])


def boundary_scores(pred, truth, tol: float = 0.3) -> dict:
    """Match predicted to true boundary times (s), each used once, within ``tol`` s.

    Returns precision, recall, F1 and the mean absolute time error of the matches.
    """
    pred, truth = np.sort(np.asarray(pred, float)), np.sort(np.asarray(truth, float))
    pairs = sorted((abs(p - g), i, j) for i, p in enumerate(pred) for j, g in enumerate(truth) if abs(p - g) <= tol)
    used_p, used_g, err = set(), set(), []
    for d, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            err.append(d)
    tp = len(err)
    prec = tp / len(pred) if len(pred) else 0.0
    rec = tp / len(truth) if len(truth) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "mae_s": float(np.mean(err)) if err else float("nan")}
