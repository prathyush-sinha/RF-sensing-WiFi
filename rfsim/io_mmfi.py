"""Read the MM-Fi dataset (NeurIPS 2023) and turn its real WiFi into spectrograms.

MM-Fi is not part of this repository (licence CC BY-NC 4.0). Get it from
https://github.com/ybhbingo/MMFi_dataset and pass its root folder.

Layout::

    <root>/E01..E04/S01..S40/A01..A27/wifi-csi/frame001.mat .. frame297.mat
    <root>/E01..E04/S01..S40/A01..A27/ground_truth.npy        (297, 17, 3)

Each ``frameXXX.mat`` holds ``CSIamp`` (3 receive antennas, 114 subcarriers,
10 samples): CSI amplitude only, about 100 samples per second, 30 s per action.

The real signal is turned into the same kind of spectrogram as the simulation:
power |H|^2 per subcarrier, the slow part removed (0.15 s moving mean), STFT with a
0.4 s Hamming window. Spectrogram magnitudes of all subcarriers of one antenna are
averaged, so each receive antenna gives one "link" spectrogram.
"""

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .spectrogram import remove_low_freq, spectrogram

CSI_FS = 100.0          # samples per second after MM-Fi's own averaging
FRAME_FS = 10.0         # synchronized frames per second

ACTIONS = {
    "A01": "stretching and relaxing", "A02": "chest expansion (horizontal)",
    "A03": "chest expansion (vertical)", "A04": "twist (left)", "A05": "twist (right)",
    "A06": "mark time", "A07": "limb extension (left)", "A08": "limb extension (right)",
    "A09": "lunge (toward left-front)", "A10": "lunge (toward right-front)",
    "A11": "limb extension (both)", "A12": "squat", "A13": "raising hand (left)",
    "A14": "raising hand (right)", "A15": "lunge (toward left side)",
    "A16": "lunge (toward right side)", "A17": "waving hand (left)", "A18": "waving hand (right)",
    "A19": "picking up things", "A20": "throwing (toward left side)",
    "A21": "throwing (toward right side)", "A22": "kicking (toward left side)",
    "A23": "kicking (toward right side)", "A24": "body extension (left)",
    "A25": "body extension (right)", "A26": "jumping up", "A27": "bowing",
}

# Leg and whole-body actions, left and right merged (8 classes).
CLASS_MAP = {
    "A06": "mark_time", "A09": "front_lunge", "A10": "front_lunge", "A12": "squat",
    "A15": "side_lunge", "A16": "side_lunge", "A19": "pick_up", "A22": "kick", "A23": "kick",
    "A26": "jump_up", "A27": "bow",
}


def iter_sequences(root, actions=None):
    """Yield (env, subject, action, folder) for every action folder under ``root``."""
    for env in sorted(Path(root).glob("E0*")):
        for subj in sorted(env.glob("S*")):
            for act in sorted(subj.glob("A*")):
                if actions is None or act.name in actions:
                    yield env.name, subj.name, act.name, act


def _fill_bad(x: np.ndarray) -> np.ndarray:
    """Replace inf/nan along time (axis 0) by linear interpolation, per channel."""
    x = np.array(x, float)
    x[~np.isfinite(x)] = np.nan
    flat = x.reshape(len(x), -1)
    n = np.arange(len(x))
    for j in np.flatnonzero(np.isnan(flat).any(axis=0)):
        good = ~np.isnan(flat[:, j])
        flat[:, j] = np.interp(n, n[good], flat[good, j]) if good.any() else 0.0
    return flat.reshape(x.shape)


def load_csi(action_dir) -> np.ndarray:
    """CSI amplitude of one action as (samples, antennas, subcarriers), at ``CSI_FS``."""
    files = sorted((Path(action_dir) / "wifi-csi").glob("frame*.mat"))
    if not files:
        raise FileNotFoundError(f"no wifi-csi frames in {action_dir}")
    # each frame: (antennas, subcarriers, 10 samples) -> (10, antennas, subcarriers)
    frames = [np.moveaxis(np.asarray(loadmat(f)["CSIamp"], float), -1, 0) for f in files]
    return _fill_bad(np.concatenate(frames, axis=0))


def load_ground_truth(action_dir) -> np.ndarray:
    """3-D keypoints (frames, 17, 3) at ``FRAME_FS``."""
    return np.load(Path(action_dir) / "ground_truth.npy")


def csi_spectrograms(amp: np.ndarray, fs: float = CSI_FS, window_s: float = 0.4, lowfreq_s: float = 0.15,
                     freqs=None):
    """Spectrograms (antennas, F, K) from CSI amplitude (samples, antennas, subcarriers).

    Returns (sp, freqs, times). Default frequencies: 1 to fs/2 Hz in 1 Hz steps.
    """
    if freqs is None:
        freqs = np.arange(1, int(fs // 2) + 1, dtype=float)
    win = int(np.floor(window_s * fs + 1e-9))
    w_low = int(round(lowfreq_s * fs))
    out = []
    for a in range(amp.shape[1]):
        p = amp[:, a, :] ** 2                                    # power per subcarrier
        acc = None
        for s in range(p.shape[1]):
            S, F, T = spectrogram(remove_low_freq(p[:, s], w_low), fs, win, freqs)
            acc = S if acc is None else acc + S
        out.append(acc / p.shape[1])
    return np.stack(out), F, T


def load_segments(csv_path) -> dict:
    """MM-Fi's repetition labels (``MMFi_action_segments.csv``).

    Returns {(env, subject, action): (n, 2) int array} of 1-based, inclusive frame
    ranges at ``FRAME_FS``. The ranges touch: each end frame + 1 is the next start.
    """
    import csv
    out = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            segs = [tuple(int(v) for v in s.strip().split("-")) for s in r["Segments"].split(";") if s.strip()]
            out[(r["Environment"], r["Student"], r["Action"])] = np.asarray(segs, int).reshape(-1, 2)
    return out


def segments_to_times(segs: np.ndarray, fs: float = FRAME_FS) -> list:
    """Frame ranges -> (t0, t1) in seconds; frame k (1-based) starts at (k - 1) / fs."""
    return [((a - 1) / fs, b / fs) for a, b in segs]
