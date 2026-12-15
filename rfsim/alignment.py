"""3D mesh alignment via eigen-analysis (Sec. 3.2 and 4.2.2 of the paper).

The mesh from the vision model is in a camera-dependent frame. We find a
reference frame with a known body pose (standing or lying), build the
body's Local Coordinate System (LCS) from the torso point cloud, and rotate
all frames into the Global Coordinate System (GCS) of the sensing setup.
This module reproduces the per-activity rules of the original MATLAB code.
"""

import numpy as np
from scipy.signal import find_peaks

from .body_parts import BACK_TORSO, FRONT_TORSO

MARGIN_EXPAND = 40        # pixels added around the Mask R-CNN box (get_mask.py)
MIN_PEAK_DISTANCE = 25    # frames, as in the MATLAB findpeaks call


def local_coordinate_system(verts, part_idx, left_toes_idx):
    """Return unit vectors (x', y', z') of the LCS.

    x' = smallest principal axis of the part (front-back of the torso),
    z' = largest principal axis (bottom-top), y' = z' x x'.
    """
    pts = verts[part_idx]
    c = pts - pts.mean(axis=0)
    w, v = np.linalg.eigh(c.T @ c)          # ascending eigenvalues
    lx, lz = v[:, 0].copy(), v[:, 2].copy()
    if (verts[FRONT_TORSO] - verts[BACK_TORSO]) @ lx < 0:
        lx = -lx
    if (verts[FRONT_TORSO] - verts[left_toes_idx[0]]) @ lz < 0:
        lz = -lz
    ly = np.cross(lz, lx)
    return lx, ly, lz


def rot_y(theta_deg: float) -> np.ndarray:
    """Matrix used as ``v @ rot_y(theta).T`` (rotation about the y axis)."""
    c, s = np.cos(np.radians(theta_deg)), np.sin(np.radians(theta_deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def original_pt_location(x, box, cams, frame_shape):
    """Map a 3D point of the cropped-image mesh back to frame pixels (col, row)."""
    x = np.array(x, dtype=float).reshape(-1, 3)
    h, w = frame_shape
    x_min = max(box[1] - MARGIN_EXPAND, 0)
    y_min = max(box[0] - MARGIN_EXPAND, 0)
    x_max = min(box[3] + MARGIN_EXPAND, w - 1)
    y_max = min(box[2] + MARGIN_EXPAND, h - 1)
    largest = max(y_max - y_min, x_max - x_min)
    smallest = min(y_max - y_min, x_max - x_min)
    x[:, 0] = x[:, 0] + cams[1]
    x[:, 2] = -x[:, 2] + cams[2]
    x = x * largest / 2
    if y_max - y_min >= x_max - x_min:
        x[:, 2] += y_min + largest / 2
        x[:, 0] += x_min + smallest / 2
    else:
        x[:, 0] += x_min + largest / 2
        x[:, 2] += y_min + smallest / 2
    return np.stack([x[:, 0], x[:, 2]], axis=1)


def autocorr(y: np.ndarray, num_lags: int) -> np.ndarray:
    """Sample autocorrelation for lags 0..num_lags (like MATLAB autocorr)."""
    y = np.asarray(y, float) - np.mean(y)
    denom = y @ y
    n = len(y)
    return np.array([(y[: n - k] @ y[k:]) / denom for k in range(num_lags + 1)])


def estimate_period(signal: np.ndarray) -> float:
    """Repetition period (frames) from the box-shape autocorrelation."""
    n = len(signal)
    lags = n - 50 if n - 50 > 0 else n - 1
    acf = autocorr(signal, lags)
    # MATLAB findpeaks removes peaks within <= MinPeakDistance; scipy keeps >= distance
    peaks, _ = find_peaks(acf, distance=MIN_PEAK_DISTANCE + 1)
    locs = peaks + 1                         # MATLAB 1-based indices
    return float(np.mean(np.diff(np.concatenate([[0], locs]))))


def period_start_frames(ref_frame_1based: int, period: float, num_frames: int):
    """Frames (1-based, fractional) where repetitions start, anchored at ref frame."""
    k = np.arange(int(np.floor((num_frames + 2 * period) / period + 1e-10)) + 1)
    starts = -period + k * period
    j = int(np.argmin(np.abs(ref_frame_1based - starts)))
    shift = abs(ref_frame_1based - starts[j])
    starts = starts + shift * np.sign(ref_frame_1based - starts[j])
    return starts[(starts >= 0) & (starts <= num_frames)]


def align(video, parts):
    """Align all frames of ``video`` (VideoMeshes) to the GCS.

    Returns (verts (T, 6890, 3), period_start_frames (1-based)).
    """
    verts = video.verts.copy()
    joints = video.joints
    boxes = video.boxes
    n = len(verts)
    cls, cat = video.activity, video.category
    box_h = boxes[:, 2] - boxes[:, 0]
    box_w = boxes[:, 3] - boxes[:, 1]
    lf, rf = parts["left_foot_idx"], parts["right_foot_idx"]
    feet = np.concatenate([lf, rf])

    if cat in (1, 2):   # standing activities (deadlift, lunges, leg raise)
        sig = box_h if cat == 1 else box_h - box_w
        ref = int(np.argmax(sig))
        period = estimate_period(sig)
        if cls == "lateral lunge":
            period *= 2                       # left + right lunge = one period
        lx, ly, lz = local_coordinate_system(
            verts[ref], np.concatenate([parts["torso_vts_idx"], parts["leg1_idx"], parts["leg2_idx"]]),
            parts["left_toes_idx"])
        R = np.stack([lx, ly, lz], axis=1)
        shape = video.frame_shape
        la_ref = original_pt_location(joints[ref, 0], boxes[ref], video.cams[ref], shape)
        ra_ref = original_pt_location(joints[ref, 5], boxes[ref], video.cams[ref], shape)
        adj = (verts[ref] - verts[ref].mean(axis=0)) @ R
        la_fixed = adj[lf].mean(axis=0) - adj[feet].mean(axis=0)
        ra_fixed = adj[rf].mean(axis=0) - adj[feet].mean(axis=0)

        for i in range(n):
            v = (verts[i] - verts[i].mean(axis=0)) @ R
            if cls == "lateral lunge":        # keep the trunk from tilting forward
                U, _, _ = np.linalg.svd(v.T, full_matrices=False)
                wc = int(np.argmax(np.abs(U[0])))
                U = U * np.sign(U[0, wc])
                theta = max(np.degrees(np.arctan(U[2, wc] / U[0, wc])), 0.0)
                v = v @ rot_y(theta).T
                lchk = np.linalg.norm(la_ref - original_pt_location(joints[i, 0], boxes[i], video.cams[i], shape))
                rchk = np.linalg.norm(ra_ref - original_pt_location(joints[i, 5], boxes[i], video.cams[i], shape))
                if lchk >= rchk:              # same anchor rule as the MATLAB code
                    v = v - v[lf].mean(axis=0) + la_fixed
                else:
                    v = v - v[rf].mean(axis=0) + ra_fixed
            if cls == "stiff-leg deadlift":   # keep the legs upright
                _, _, zc = local_coordinate_system(
                    v, np.concatenate([parts["leg1_idx"], parts["leg2_idx"]]), parts["left_toes_idx"])
                theta = np.degrees(np.arccos(abs(zc[2]) / np.hypot(zc[0], zc[2]))) * 0.75
                v = v @ rot_y(theta).T
                v = v - v[feet].mean(axis=0)
            verts[i] = v
        starts = period_start_frames(ref + 1, period, n)

    elif cat == 8:      # sit-up: reference = widest box (lying down)
        ref = int(np.argmax(box_w))
        lx, ly, lz = local_coordinate_system(
            verts[ref], np.concatenate([parts["torso_vts_idx"], rf, lf]), parts["left_toes_idx"])
        R = np.stack([-lz, ly, lx], axis=1)  # body x' -> global z, z' -> -x
        hip = parts["hip_idx"]
        for i in range(n):
            v = (verts[i] - verts[i].mean(axis=0)) @ R
            verts[i] = v - v[hip].mean(axis=0)
        period = estimate_period(box_w)
        starts = period_start_frames(ref + 1, period, n)

    else:
        starts = np.array([np.nan])
    return verts, starts
