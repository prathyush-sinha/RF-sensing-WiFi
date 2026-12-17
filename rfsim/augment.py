"""Data augmentation for simulated training data (new in rfsim).

The paper shifts the person by U[-0.1, 0.1] m in x and y, 10 times per mesh.
Here we add more physical changes that a real test will contain:
a turn of the person, a different speed, a different body size, and small
errors in the Tx/Rx positions. Each function returns new arrays; inputs do not change.
"""

from dataclasses import dataclass, replace

import numpy as np

from .align_general import rot_z
from .config import Link, SimConfig


@dataclass
class AugmentSpec:
    shift_m: float = 0.10          # +- shift of the person in x and y (paper value)
    yaw_deg: float = 15.0          # +- turn about the vertical axis
    speed: tuple = (0.85, 1.15)    # range of playback speed factors
    height_scale: tuple = (0.92, 1.08)
    txrx_jitter_m: float = 0.05    # +- error of each antenna position, per axis


def shift_and_turn(verts, dx, dy, yaw_deg):
    """Turn the person about the vertical axis through the origin, then shift."""
    v = verts @ rot_z(np.radians(yaw_deg)).T
    return v + np.array([dx, dy, 0.0])


def scale_body(verts, factor):
    """Scale the body about its floor point (keeps the feet on the floor)."""
    c = verts.reshape(-1, 3).mean(axis=0)
    c[2] = 0.0
    return (verts - c) * factor + c


def change_speed(t, factor):
    """Same motion, played ``factor`` times faster."""
    return np.asarray(t) / factor


def jitter_links(cfg: SimConfig, rng, sigma):
    links = [Link(l.name, l.tx + rng.uniform(-sigma, sigma, 3), l.rx + rng.uniform(-sigma, sigma, 3))
             for l in cfg.links]
    return replace(cfg, links=links)


def random_augment(t, verts, cfg, rng, spec: AugmentSpec = AugmentSpec()):
    """One random augmented copy. Returns (t, verts, cfg, params)."""
    p = {
        "dx": rng.uniform(-spec.shift_m, spec.shift_m),
        "dy": rng.uniform(-spec.shift_m, spec.shift_m),
        "yaw": rng.uniform(-spec.yaw_deg, spec.yaw_deg),
        "speed": rng.uniform(*spec.speed),
        "height": rng.uniform(*spec.height_scale),
    }
    v = scale_body(verts, p["height"])
    v = shift_and_turn(v, p["dx"], p["dy"], p["yaw"])
    t2 = change_speed(t, p["speed"])
    cfg2 = jitter_links(cfg, rng, spec.txrx_jitter_m) if spec.txrx_jitter_m > 0 else cfg
    return t2, v, cfg2, p
