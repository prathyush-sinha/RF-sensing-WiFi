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


# ---------------------------------------------------------------------------
# MM-Fi layout (Yang et al., NeurIPS 2023). Only part of it is published:
# the WiFi transmitter is 0.75 m from the person, and the sensor platform is 3.0 m
# in front of the person. We put the receiver (3 antennas) on the platform and
# leave the direction of the transmitter as a parameter. Training data should
# sample this direction at random (``random_mmfi_config``) so the classifier does
# not depend on it.
# ---------------------------------------------------------------------------
MMFI_FC = 5.32e9          # 5 GHz band, 40 MHz channel; exact channel not published


def mmfi_links(tx_angle_deg: float = 180.0, tx_dist: float = 0.75, rx_dist: float = 3.0,
               tx_height: float = 1.0, rx_height: float = 1.0, antenna_spacing: float = 0.03) -> list:
    """1 Tx and 3 Rx antennas. The person faces +x; angle 0 = Tx in front, 180 = behind."""
    a = np.radians(tx_angle_deg)
    tx = np.array([tx_dist * np.cos(a), tx_dist * np.sin(a), tx_height])
    return [Link(f"rx{k + 1}", tx, np.array([rx_dist, (k - 1) * antenna_spacing, rx_height]))
            for k in range(3)]


def mmfi_config(**link_kwargs) -> SimConfig:
    """Simulation settings that match MM-Fi's CSI: 100 samples/s, Doppler 1-50 Hz."""
    return SimConfig(
        fc=MMFI_FC, links=mmfi_links(**link_kwargs), ts=0.01, smooth_window=40,
        densify=((0, 0, 0, 0),) * 3, freqs=np.arange(1, 51, dtype=float))


def random_mmfi_config(rng) -> SimConfig:
    """MM-Fi layout with the unknown parts drawn at random."""
    return mmfi_config(tx_angle_deg=rng.uniform(0, 360), tx_height=rng.uniform(0.8, 1.4),
                       rx_height=rng.uniform(0.8, 1.4), rx_dist=rng.uniform(2.7, 3.3))
