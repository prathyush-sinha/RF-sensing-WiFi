"""Simulation settings. Defaults follow the IMWUT 2020 case study (Fig. 3)."""

from dataclasses import dataclass, field

import numpy as np

C_LIGHT = 3e8


@dataclass
class Link:
    """One WiFi link: a transmitter and a receiver position in metres (GCS)."""

    name: str
    tx: np.ndarray
    rx: np.ndarray


def default_links() -> list:
    """The three links of the paper: x (in front), y (to the left), z (above)."""
    return [
        Link("x", np.array([2.0, 2.0, 0.76]), np.array([2.0, -2.0, 0.76])),
        Link("y", np.array([2.0, 2.0, 0.76]), np.array([-2.0, 2.0, 0.76])),
        Link("z", np.array([-0.20, 0.25, 2.75]), np.array([-0.20, -0.25, 2.75])),
    ]


@dataclass
class SimConfig:
    fc: float = 5.18e9                 # carrier frequency (Hz)
    links: list = field(default_factory=default_links)
    beamwidth: float = 40.0            # specular beam parameter (deg^2), as in the paper code
    hpr_param: float = 2.25            # hidden-point-removal radius exponent
    ts: float = 0.005                  # resampling step of the mesh (s) -> 200 Hz
    smooth_window: int = 80            # moving-mean window over time (samples)
    knn_normals: int = 12              # neighbours for surface-normal estimation
    # body parts used: head, torso, left leg, right leg (arms are always removed)
    body_part_scale: tuple = (1.0, 1.0, 1.0, 1.0)
    # densify sparse parts with a 2-D grid (per link, per part), and grid step (m)
    densify: tuple = ((0, 0, 0, 0), (0, 0, 0, 0), (1, 0, 0, 0))
    densify_res: tuple = (0.01, 0.02, 0.01, 0.01)
    # spectrogram
    stft_window_s: float = 0.4
    lowfreq_window_s: float = 0.15
    freqs: np.ndarray = field(default_factory=lambda: np.arange(1, 101, dtype=float))

    @property
    def wavelength(self) -> float:
        return C_LIGHT / self.fc
