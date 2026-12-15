"""SMPL body-part vertex indices (0-based).

The index files ship with the IMWUT 2020 release (folder ``MeshInfoMatFiles``).
They are not copied into this repository; pass the folder path instead.
"""

from pathlib import Path

import numpy as np
from scipy.io import loadmat

N_SMPL_VERTS = 6890
FRONT_TORSO = 3050   # 3051 in MATLAB (1-based)
BACK_TORSO = 460     # 461 in MATLAB


def _load(folder: Path, fname: str) -> dict:
    d = loadmat(folder / fname)
    return {k: np.asarray(v).ravel().astype(np.int64) - 1
            for k, v in d.items() if not k.startswith("__")}


def load_body_parts(mesh_info_dir) -> dict:
    """Return a dict name -> 0-based index array.

    ``noarm_*`` arrays index into the arm-free vertex subset ``noarm``.
    """
    folder = Path(mesh_info_dir)
    parts = {}
    for f in sorted(folder.glob("*.mat")):
        parts.update(_load(folder, f.name))
    arms = np.concatenate([parts["left_arm_idx"], parts["right_arm_idx"]])
    parts["noarm"] = np.setdiff1d(np.arange(N_SMPL_VERTS), arms)
    return parts
