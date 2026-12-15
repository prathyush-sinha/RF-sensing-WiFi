"""Hidden Point Removal (HPR).

S. Katz, A. Tal, R. Basri, "Direct Visibility of Point Sets", ACM SIGGRAPH 2007.
Re-implemented from the paper.
"""

import numpy as np
from scipy.spatial import ConvexHull


def hpr(points: np.ndarray, viewpoint: np.ndarray, param: float = 2.25) -> np.ndarray:
    """Return sorted indices of ``points`` (N, 3) visible from ``viewpoint`` (3,)."""
    p = points - viewpoint
    normp = np.linalg.norm(p, axis=1, keepdims=True)
    radius = normp.max() * 10.0 ** param
    flipped = p + 2.0 * (radius - normp) * p / normp          # spherical flipping
    hull = ConvexHull(np.vstack([flipped, np.zeros((1, 3))]))
    idx = np.unique(hull.vertices)
    return idx[idx < len(points)]                             # drop the viewpoint
