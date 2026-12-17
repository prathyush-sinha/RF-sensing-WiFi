"""End-to-end: aligned mesh sequence -> simulated signals -> spectrograms."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.interpolate import CubicSpline

from .alignment import align
from .born import simulate_link
from .spectrogram import power_spectrogram


def movmean(x: np.ndarray, k: int, axis: int = 0) -> np.ndarray:
    """Centered moving mean with shrinking ends (MATLAB movmean / smoothdata).

    For even k the window holds k/2 samples before and k/2-1 after.
    """
    x = np.moveaxis(x, axis, 0)
    n = x.shape[0]
    before, after = k // 2, (k - 1) // 2 if k % 2 else k // 2 - 1
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)])
    i = np.arange(n)
    lo = np.clip(i - before, 0, n)
    hi = np.clip(i + after + 1, 0, n)
    shape = (n,) + (1,) * (x.ndim - 1)
    out = (c[hi] - c[lo]) / (hi - lo).reshape(shape)
    return np.moveaxis(out, 0, axis)


def resample(t: np.ndarray, verts: np.ndarray, ts: float, smooth: int):
    """Spline-resample (T, N, 3) to a uniform grid, then smooth over time."""
    n = int(np.floor(t[-1] / ts + 1e-9)) + 1
    tq = np.arange(n) * ts
    flat = verts.reshape(len(t), -1)
    out = CubicSpline(t, flat, axis=0)(tq)       # not-a-knot, like MATLAB 'spline'
    out = movmean(out, smooth, axis=0)
    return tq, out.reshape(n, *verts.shape[1:])


def _sim_chunk(args):
    verts_chunk, link_idx, link, parts, cfg = args
    return simulate_link(verts_chunk, link_idx, link, parts, cfg)


def simulate_sequence(t, verts, parts, cfg, workers: int = 1, chunk: int = 200):
    """Simulate all links for an aligned sequence ``verts`` (T, 6890, 3) at times ``t``.

    Returns a dict with spectrograms ``sp`` (links, F, K), ``F``, ``T``,
    raw signals ``rs`` (links, samples) and the resampled time ``tq``.
    """
    tq, v = resample(t, verts[:, parts["noarm"], :], cfg.ts, cfg.smooth_window)
    rs_all, sp_all = [], []
    for li, link in enumerate(cfg.links):
        jobs = [(v[s:s + chunk], li, link, parts, cfg) for s in range(0, len(v), chunk)]
        if workers > 1:
            with ProcessPoolExecutor(workers) as ex:
                rs = np.concatenate(list(ex.map(_sim_chunk, jobs)))
        else:
            rs = np.concatenate([_sim_chunk(j) for j in jobs])
        S, F, T = power_spectrogram(rs, cfg.ts, cfg.stft_window_s, cfg.lowfreq_window_s, cfg.freqs)
        rs_all.append(rs)
        sp_all.append(S)
    return {"sp": np.stack(sp_all), "F": F, "T": T, "rs": np.stack(rs_all), "tq": tq}


def simulate_video(video, parts, cfg, workers: int = 1, chunk: int = 200):
    """Paper pipeline for one IMWUT sample video: per-activity alignment, then simulation."""
    verts, starts = align(video, parts)
    if np.all(np.isnan(starts)):
        period_times = np.array([0.0])
    else:
        frames = np.arange(1, len(video.t) + 1)
        period_times = np.interp(starts, frames, video.t, left=np.nan, right=np.nan)
    res = simulate_sequence(video.t, verts, parts, cfg, workers, chunk)
    res["period_start_times"] = period_times
    return res
