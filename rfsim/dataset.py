"""Simulated training set: mesh clips -> augmented copies -> spectrograms on disk.

Layout on disk (one file per augmented copy)::

    <root>/<label>/<clip>__c<k>.npz

Each file holds ``sp`` (links, F, K) float32, ``F`` (Hz), ``T`` (s, column centre
times), ``fs`` (Hz), ``reps`` (n, 2) repetition times in s, ``label``, ``clip``,
``copy`` and the augmentation ``params``. Copy 0 has no augmentation.

All copies of one clip share the clip name, so a train/test split by clip keeps
copies of the same video out of the test set.
"""

import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .align_general import align_world
from .augment import AugmentSpec, random_augment
from .config import SimConfig
from .features import paper_features, slice_columns
from .io_mesh import MeshSequence
from .pipeline import simulate_sequence
from .segment import mesh_repetitions


@dataclass
class Sample:
    sp: np.ndarray        # (L, F, K)
    F: np.ndarray
    T: np.ndarray
    fs: float
    reps: np.ndarray      # (n, 2) seconds
    label: str
    clip: str
    copy: int

    @property
    def group(self) -> str:
        """Clip id that is unique over classes (clip names such as "v-6" repeat)."""
        return f"{self.label}/{self.clip}"

    @property
    def key(self) -> str:
        """One recording: a clip copy."""
        return f"{self.group}__c{self.copy}"


def sample_path(root, label, clip, copy) -> Path:
    return Path(root) / label / f"{clip}__c{copy}.npz"


def simulate_clip(seq: MeshSequence, clip: str, parts, cfg: SimConfig, out_root, n_copies: int = 10,
                  seed: int = 0, spec: AugmentSpec = AugmentSpec(), workers: int = 1, overwrite=False,
                  cfg_sampler=None):
    """Simulate copy 0 (no change) and ``n_copies`` augmented copies of one clip.

    ``cfg_sampler(rng) -> SimConfig`` draws a new sensing layout for each augmented
    copy (e.g. ``rfsim.config.random_mmfi_config``); copy 0 always uses ``cfg``.
    Existing files are kept unless ``overwrite`` (so a long run can resume).
    Returns the list of written paths.
    """
    verts, _ = align_world(seq.verts, parts)
    reps, period = mesh_repetitions(seq.t, verts)
    rng = np.random.default_rng([seed, zlib.crc32(clip.encode())])
    written = []
    for k in range(n_copies + 1):
        # draw the random numbers even when the file exists, so copies stay reproducible
        base = cfg_sampler(rng) if cfg_sampler is not None else cfg
        t2, v2, cfg2, p = random_augment(seq.t, verts, base, rng, spec)
        if k == 0:
            t2, v2, cfg2 = seq.t, verts, cfg
            p = {"dx": 0.0, "dy": 0.0, "yaw": 0.0, "speed": 1.0, "height": 1.0}
        path = sample_path(out_root, seq.label, clip, k)
        if path.exists() and not overwrite:
            written.append(path)
            continue
        res = simulate_sequence(t2, v2, parts, cfg2, workers=workers)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, sp=res["sp"].astype(np.float32), F=res["F"], T=res["T"], fs=1.0 / cfg2.ts,
            amp=np.abs(res["rs"]).astype(np.float32),   # |received signal| per link, at fs (like CSI amplitude)
            reps=np.asarray(reps, float).reshape(-1, 2) / p["speed"], label=seq.label, clip=clip, copy=k,
            period_s=period / p["speed"], params=json.dumps({k_: float(v) for k_, v in p.items()}))
        written.append(path)
    return written


def load_sample(path) -> Sample:
    d = np.load(path, allow_pickle=False)
    return Sample(sp=d["sp"], F=d["F"], T=d["T"], fs=float(d["fs"]), reps=d["reps"].reshape(-1, 2),
                  label=str(d["label"]), clip=str(d["clip"]), copy=int(d["copy"]))


def load_samples(root, labels=None) -> list:
    paths = sorted(Path(root).glob("*/*__c*.npz"))
    out = [load_sample(p) for p in paths]
    return [s for s in out if labels is None or s.label in labels]


def repetition_table(samples):
    """Paper features for every repetition.

    Returns X (n, 33), labels (n,), groups (n, label/clip), recording keys (n,) for fusion.
    """
    X, y, clips, keys = [], [], [], []
    for s in samples:
        for t0, t1 in s.reps:
            sl = slice_columns(s.T, t0, t1)
            if sl.stop - sl.start < 10:
                continue
            X.append(paper_features(s.sp[:, :, sl], s.F, s.fs))
            y.append(s.label)
            clips.append(s.group)
            keys.append(s.key)
    return np.asarray(X), np.asarray(y), np.asarray(clips), np.asarray(keys)
