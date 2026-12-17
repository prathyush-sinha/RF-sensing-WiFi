"""One alignment rule for every activity (new in rfsim).

The paper aligns HMR meshes with hand-written rules per activity, because HMR
gives each frame in camera axes with no gravity direction. World-grounded
mesh models (e.g. GVHMR) already give the up direction. Then only three
things are unknown, and they are the same for every activity:

1. Heading. The body's left direction (left hip/leg minus right hip/leg),
   projected on the floor and averaged over time, is turned to +y.
   For standing poses the person then faces +x, as in Fig. 3 of the paper.
   For lying on the back the head points to -x, as in the paper's sit-up rule.
2. Floor. The lowest body points over the sequence are put at z = 0.
3. Position. The time-average of the pelvis is put above the origin.

One rigid transform is used for the whole sequence, so real body motion
(steps, jumps, hip movement) stays in the data.
"""

import numpy as np

from .alignment import autocorr, MIN_PEAK_DISTANCE
from scipy.signal import find_peaks


def _centroid(verts, idx):
    return verts[:, idx, :].mean(axis=1)                       # (T, 3)


def left_direction(verts, parts) -> np.ndarray:
    """Per-frame horizontal unit vector to the person's left, (T, 2)."""
    left = np.concatenate([parts["left_thigh_idx"], parts["left_foot_idx"]])
    right = np.concatenate([parts["right_thigh_idx"], parts["right_foot_idx"]])
    v = (_centroid(verts, left) - _centroid(verts, right))[:, :2]
    return v


def heading_angle(verts, parts) -> float:
    """Angle (rad) of the mean left direction in the floor plane."""
    v = left_direction(verts, parts)
    m = v.sum(axis=0)              # longer vectors (clear left-right) weigh more
    return float(np.arctan2(m[1], m[0]))


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def align_world(verts, parts, floor_percentile: float = 5.0):
    """Align a z-up mesh sequence (T, 6890, 3) to the sensing GCS.

    Returns (aligned verts, info dict with 'heading_deg' and 'offset').
    """
    ang = heading_angle(verts, parts)
    R = rot_z(np.pi / 2 - ang)          # left -> +y
    v = verts @ R.T
    floor = np.percentile(v[:, :, 2].min(axis=1), floor_percentile)
    pelvis = _centroid(v, parts["hip_idx"]).mean(axis=0)
    offset = np.array([pelvis[0], pelvis[1], floor])
    return v - offset, {"heading_deg": float(np.degrees(ang)), "offset": offset}


def body_extent_signal(verts) -> np.ndarray:
    """1-D signal that follows the repetitions: main component of the 3-D box size."""
    ext = verts.max(axis=1) - verts.min(axis=1)                # (T, 3)
    ext = ext - ext.mean(axis=0)
    _, _, vt = np.linalg.svd(ext, full_matrices=False)
    return ext @ vt[0]


def estimate_period_frames(signal, min_distance: int = MIN_PEAK_DISTANCE) -> float:
    """Repetition period in frames: mean spacing of the autocorrelation peaks."""
    n = len(signal)
    acf = autocorr(signal, max(n - 50, n // 2))
    peaks, _ = find_peaks(acf, distance=min_distance + 1)
    if len(peaks) == 0:
        return float("nan")
    locs = peaks + 1
    return float(locs[-1] / len(locs))
