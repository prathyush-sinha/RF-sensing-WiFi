"""Compare predicted 3-D body joints with ground-truth keypoints (e.g. GVHMR vs MM-Fi).

MM-Fi gives 17 Human3.6M-style keypoints; GVHMR gives SMPL-X body joints. The 13 joints
that both have are compared after a similarity alignment (rotation, scale, shift).
"""

import numpy as np

# H3.6M-17 index -> SMPL-X joint index (pelvis, hips, knees, ankles, shoulders, elbows, wrists)
H36M_TO_SMPLX = {0: 0, 1: 2, 2: 5, 3: 8, 4: 1, 5: 4, 6: 7, 11: 16, 12: 18, 13: 20, 14: 17, 15: 19, 16: 21}
# the same joints with left and right swapped on the H3.6M side
_SWAP = {1: 4, 2: 5, 3: 6, 4: 1, 5: 2, 6: 3, 11: 14, 12: 15, 13: 16, 14: 11, 15: 12, 16: 13, 0: 0}


def similarity_align(src: np.ndarray, dst: np.ndarray):
    """Best s, R, t with s * src @ R.T + t ~ dst (Umeyama). src, dst: (N, 3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (a ** 2).sum()
    return s, R, mu_d - s * mu_s @ R.T


def compare_joints(pred: np.ndarray, gt: np.ndarray) -> dict:
    """pred (T, 22+, 3) SMPL-X joints, gt (T, 17, 3) H3.6M keypoints, same frames.

    Returns errors in metres:
    - ``mpjpe_seq``: after ONE similarity transform for the whole sequence (motion and
      position over time must match),
    - ``pa_mpjpe``: after a separate transform per frame (pose shape only),
    and ``swapped`` (True if the ground truth's left/right labels are the other way round).
    """
    T = min(len(pred), len(gt))
    best = None
    for swapped, m in ((False, H36M_TO_SMPLX), (True, {_SWAP[h]: s for h, s in H36M_TO_SMPLX.items()})):
        h_idx, s_idx = list(m.keys()), list(m.values())
        P, G = pred[:T, s_idx], gt[:T, h_idx]
        s, R, t = similarity_align(P.reshape(-1, 3), G.reshape(-1, 3))
        err = np.linalg.norm(s * P @ R.T + t - G, axis=-1).mean()
        if best is None or err < best[0]:
            best = (err, swapped, P, G)
    err, swapped, P, G = best
    pa = []
    for p, g in zip(P, G):
        s, R, t = similarity_align(p, g)
        pa.append(np.linalg.norm(s * p @ R.T + t - g, axis=-1).mean())
    return {"mpjpe_seq": float(err), "pa_mpjpe": float(np.mean(pa)), "swapped": swapped, "frames": T}
