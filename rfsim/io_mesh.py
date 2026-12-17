"""Generic mesh-sequence format and the GVHMR loader.

A ``MeshSequence`` holds SMPL vertices (6,890 points) over time in metres,
with the z axis pointing up (against gravity). Any mesh source can be
converted to it: GVHMR, motion capture (e.g. SMPL-X fits), or the IMWUT
sample meshes after the paper's alignment.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class MeshSequence:
    t: np.ndarray                  # (T,) seconds, starts at 0
    verts: np.ndarray              # (T, 6890, 3) metres, z up
    label: str = ""
    source: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def fps(self) -> float:
        return float((len(self.t) - 1) / self.t[-1]) if len(self.t) > 1 else 0.0


def yup_to_zup(a: np.ndarray) -> np.ndarray:
    """(x, y, z) with y up -> (z, x, y) with z up. A cyclic swap keeps handedness."""
    return np.stack([a[..., 2], a[..., 0], a[..., 1]], axis=-1)


def save_sequence(path, seq: MeshSequence) -> None:
    np.savez_compressed(path, t=seq.t, verts=seq.verts.astype(np.float32), label=seq.label,
                        source=seq.source, up_axis="z")


def load_sequence(path) -> MeshSequence:
    """Load an ``.npz`` written by ``save_sequence`` or by ``colab/run_gvhmr.py``.

    The GVHMR export stores ``verts`` with y up (``up_axis='y'``) and ``fps``.
    """
    d = np.load(path, allow_pickle=False)
    verts = np.asarray(d["verts"], dtype=np.float64)
    up = str(d["up_axis"]) if "up_axis" in d else "z"
    if up == "y":
        verts = yup_to_zup(verts)
    elif up != "z":
        raise ValueError(f"unknown up_axis {up!r}")
    if "t" in d:
        t = np.asarray(d["t"], dtype=np.float64)
    else:
        t = np.arange(len(verts)) / float(d["fps"])
    label = str(d["label"]) if "label" in d else Path(path).stem
    source = str(d["source"]) if "source" in d else "gvhmr"
    meta = {}
    if "joints" in d:                       # SMPL-X body joints from the GVHMR export
        j = np.asarray(d["joints"], dtype=np.float64)
        meta["joints"] = yup_to_zup(j) if up == "y" else j
    return MeshSequence(t=t - t[0], verts=verts, label=label, source=source, meta=meta)
