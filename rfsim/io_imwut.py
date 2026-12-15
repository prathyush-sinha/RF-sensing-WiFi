"""Read the precomputed meshes of the IMWUT 2020 sample release.

Folder layout of the release::

    video_meshes/<activity>/v-<id>_mat_mesh/*_mesh.mat   (verts, joints3d, cams)
    video_meshes/<activity>/v-<id>_mat_mask/*_mask.mat   (person_box, person_mask)
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

# activity id (Fig. 4 of the paper) -> (folder name, alignment category, videos)
ACTIVITIES = {
    5: ("lateral lunge", 2, ("2", "5")),
    9: ("sit up", 8, ("3-4", "6")),
    10: ("stiff-leg deadlift", 1, ("4", "6")),
}

FRAME_SHAPE = (720, 1280)  # all sample videos are 1280x720


def natural_key(s: str):
    """Sort key like MATLAB natsortfiles: digit runs compare as integers."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def frame_time(name: str) -> float:
    """Time stamp (s) from a name such as 'sit up_v-6_frame-0.042_cropped_im_mesh.mat'."""
    m = re.search(r"frame-(\d+(?:\.\d+)?)", name)
    if m is None:
        raise ValueError(f"no frame time in {name!r}")
    return float(m.group(1))


@dataclass
class VideoMeshes:
    activity: str
    category: int
    video: str
    t: np.ndarray        # (T,) seconds, starts at 0
    verts: np.ndarray    # (T, 6890, 3), GCS axis order (x, z, -y) of HMR output
    joints: np.ndarray   # (T, 19, 3), same axis order
    cams: np.ndarray     # (T, 3) weak-perspective camera [s, tx, ty]
    boxes: np.ndarray    # (T, 4) person box [y1, x1, y2, x2] in pixels
    frame_shape: tuple = FRAME_SHAPE


def swap_axes(a: np.ndarray) -> np.ndarray:
    """HMR axes -> simulation axes: (x, y, z) -> (x, z, -y)."""
    return np.stack([a[..., 0], a[..., 2], -a[..., 1]], axis=-1)


def load_video(imwut_dir, activity_id: int, video: str) -> VideoMeshes:
    cls, category, _ = ACTIVITIES[activity_id]
    base = Path(imwut_dir) / "video_meshes" / cls
    mesh_dir = base / f"v-{video}_mat_mesh"
    mask_dir = base / f"v-{video}_mat_mask"
    files = sorted((p.name for p in mesh_dir.glob("*.mat")), key=natural_key)
    if not files:
        raise FileNotFoundError(mesh_dir)

    verts, joints, cams, boxes, t = [], [], [], [], []
    for name in files:
        d = loadmat(mesh_dir / name)
        verts.append(np.asarray(d["verts"], dtype=np.float64).reshape(-1, 3))
        joints.append(np.asarray(d["joints3d"], dtype=np.float64).reshape(-1, 3))
        cams.append(np.asarray(d["cams"], dtype=np.float64).ravel())
        t.append(frame_time(name))
        p = name.split("_")
        m = loadmat(mask_dir / f"{p[0]}_{p[1]}_{p[2]}_mask.mat")
        boxes.append(np.asarray(m["person_box"], dtype=np.float64).ravel())

    t = np.asarray(t)
    return VideoMeshes(
        activity=cls, category=category, video=video, t=t - t[0],
        verts=swap_axes(np.stack(verts)), joints=swap_axes(np.stack(joints)),
        cams=np.stack(cams), boxes=np.stack(boxes),
    )
