"""WiFi signal simulation with the Born approximation (Eq. 2 and 5 of the paper).

For each time sample, the received signal of one link is::

    r(t) = g(p_R, p_T) + sum_m A_m G_m g(p_R, p_m(t)) g(p_m(t), p_T)

The code (like the original) uses the combined Tx->point->Rx path length d_m:
    sum_m A_m G_m exp(j 2 pi d_m / lambda) / (4 pi d_m)
with A_m = body-part scale, and G_m a quasi-specular weight
exp(-angle^2 / (2 * beamwidth)), where angle is between the mirror
reflection of the incident ray and the direction to the receiver.
"""

import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

from .visibility import hpr

PART_KEYS = ("noarm_head_idx", "noarm_torso_idx", "noarm_left_leg_idx", "noarm_right_leg_idx")


def estimate_normals(points: np.ndarray, k: int = 12) -> np.ndarray:
    """Unit surface normals from PCA of the k nearest neighbours (incl. the point)."""
    k = min(k, len(points))
    _, nn = cKDTree(points).query(points, k=k)
    nbr = points[nn]                                   # (N, k, 3)
    c = nbr - nbr.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", c, c)
    _, vecs = np.linalg.eigh(cov)                      # ascending
    return vecs[:, :, 0]


def densify_part(pts: np.ndarray, res: float) -> np.ndarray:
    """Add points on a regular x-y grid, z linearly interpolated (like MATLAB griddata)."""
    if len(pts) < 4:
        return pts
    xs = np.arange(pts[:, 0].min(), pts[:, 0].max() + 1e-12, res)
    ys = np.arange(pts[:, 1].min(), pts[:, 1].max() + 1e-12, res)
    xq, yq = np.meshgrid(xs, ys)
    try:
        zq = griddata(pts[:, :2], pts[:, 2], (xq, yq), method="linear")
    except Exception:                                  # degenerate (flat) part
        return pts
    ok = ~np.isnan(zq.ravel())
    extra = np.stack([xq.ravel()[ok], yq.ravel()[ok], zq.ravel()[ok]], axis=1)
    return np.vstack([pts, extra])


def scatter_points(verts_noarm, link_idx, link, parts, cfg):
    """Visible, optionally densified scatterers for one time sample and link.

    Returns (points (M, 3), amplitude scale (M,), beamwidth (M,)).
    """
    vis = np.intersect1d(hpr(verts_noarm, link.tx, cfg.hpr_param),
                         hpr(verts_noarm, link.rx, cfg.hpr_param))
    pts, amp = [], []
    for p, key in enumerate(PART_KEYS):
        scale = cfg.body_part_scale[p]
        if scale == 0:
            continue
        part = verts_noarm[np.intersect1d(vis, parts[key])]
        if cfg.densify[link_idx][p]:
            part = densify_part(part, cfg.densify_res[p])
        pts.append(part)
        amp.append(np.full(len(part), scale))
    pts = np.vstack(pts)
    amp = np.concatenate(amp)
    return pts, amp, np.full(len(pts), cfg.beamwidth)


def received_signal(pts, amp, beamwidth, link, wavelength, knn=12):
    """Complex baseband signal at the receiver for one set of scatterers."""
    normals = estimate_normals(pts, knn)
    to_tx = link.tx - pts
    to_rx = link.rx - pts
    d_tx = np.linalg.norm(to_tx, axis=1)
    d_rx = np.linalg.norm(to_rx, axis=1)
    inc = -to_tx / d_tx[:, None]
    rx_dir = to_rx / d_rx[:, None]
    # mirror reflection; invariant to the sign of the normal
    ref = inc - 2.0 * np.sum(inc * normals, axis=1, keepdims=True) * normals
    cos_a = np.clip(np.sum(rx_dir * ref, axis=1), -1.0, 1.0)
    angle = np.degrees(np.arccos(cos_a))
    g = np.exp(-angle ** 2 / 2.0 / beamwidth)
    d = d_tx + d_rx
    body = np.sum(amp * g * np.exp(2j * np.pi * d / wavelength) / (4 * np.pi * d))
    d0 = np.linalg.norm(link.tx - link.rx)
    return body + np.exp(2j * np.pi * d0 / wavelength) / (4 * np.pi * d0)


def simulate_link(verts_noarm_t, link_idx, link, parts, cfg) -> np.ndarray:
    """Received signal over time for one link. verts_noarm_t: (T, N, 3)."""
    out = np.empty(len(verts_noarm_t), dtype=complex)
    for i, v in enumerate(verts_noarm_t):
        pts, amp, bw = scatter_points(v, link_idx, link, parts, cfg)
        out[i] = received_signal(pts, amp, bw, link, cfg.wavelength, cfg.knn_normals)
    return out
