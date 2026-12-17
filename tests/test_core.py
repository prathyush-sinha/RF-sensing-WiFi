import numpy as np

from rfsim.alignment import autocorr, local_coordinate_system, period_start_frames
from rfsim.born import estimate_normals, received_signal
from rfsim.config import Link
from rfsim.pipeline import movmean
from rfsim.spectrogram import quantile_curve, remove_low_freq, spectrogram
from rfsim.visibility import hpr


def test_spectrogram_peak_at_tone():
    fs, f0 = 200.0, 23.0
    t = np.arange(2000) / fs
    S, F, T = spectrogram(np.cos(2 * np.pi * f0 * t), fs, 80, np.arange(1, 101, dtype=float))
    assert S.shape == (100, 2000 - 79)
    assert F[np.argmax(S[:, 500])] == f0
    assert np.isclose(T[0], 0.2)


def test_remove_low_freq_kills_dc():
    x = np.full(500, 3.0)
    y = remove_low_freq(x, 30)
    assert np.allclose(y[30:-30], 0.0)


def test_quantile_curve():
    S = np.zeros((10, 1))
    S[2, 0] = S[7, 0] = 1.0
    F = np.arange(1, 11)
    assert quantile_curve(S, F, 0.5)[0] == 3
    assert quantile_curve(S, F, 0.7)[0] == 8


def test_movmean_even_window_matches_matlab():
    x = np.arange(10, dtype=float)
    # MATLAB: movmean(0:9, 4) = [0.5 1 1.5 2.5 3.5 4.5 5.5 6.5 7.5 8]
    expected = [0.5, 1, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8]
    assert np.allclose(movmean(x, 4), expected)


def test_autocorr_lag0_is_one():
    rng = np.random.default_rng(0)
    acf = autocorr(rng.normal(size=100), 20)
    assert acf.shape == (21,) and np.isclose(acf[0], 1.0)


def test_period_start_frames_anchor():
    starts = period_start_frames(70, 79.333, 289)
    assert np.isclose(starts[0], 70.0)
    assert np.allclose(np.diff(starts), 79.333)


def test_hpr_sphere_sees_about_half():
    rng = np.random.default_rng(1)
    p = rng.normal(size=(2000, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    vis = hpr(p, np.array([10.0, 0, 0]), 2.0)
    assert np.all(p[vis, 0] > -0.2)
    assert 0.3 < len(vis) / len(p) < 0.6


def test_normals_of_plane():
    rng = np.random.default_rng(2)
    pts = np.column_stack([rng.uniform(size=300), rng.uniform(size=300), np.zeros(300)])
    n = estimate_normals(pts, 12)
    assert np.allclose(np.abs(n[:, 2]), 1.0, atol=1e-6)


def test_single_mirror_point_born_signal():
    # one point on a mirror between Tx and Rx: specular angle 0 -> full weight
    link = Link("t", np.array([-1.0, 0, 1.0]), np.array([1.0, 0, 1.0]))
    rng = np.random.default_rng(3)
    pts = np.column_stack([rng.uniform(-0.05, 0.05, 50), rng.uniform(-0.05, 0.05, 50), np.zeros(50)])
    lam = 3e8 / 5.18e9
    r = received_signal(pts, np.ones(50), np.full(50, 40.0), link, lam)
    d0 = 2.0
    direct = np.exp(2j * np.pi * d0 / lam) / (4 * np.pi * d0)
    assert abs(r - direct) > 0                        # body adds energy
    assert abs(r - direct) <= 50 / (4 * np.pi * 2 * np.sqrt(2)) + 1e-9


def test_lcs_of_box():
    rng = np.random.default_rng(4)
    # thin in x (front-back), long in z
    pts = rng.uniform(-1, 1, size=(6890, 3)) * np.array([0.1, 0.3, 1.0])
    pts[3050] = [0.1, 0, 0.5]     # front torso
    pts[460] = [-0.1, 0, 0.5]     # back torso
    toes = np.array([10])
    pts[10] = [0, 0, -1]
    lx, ly, lz = local_coordinate_system(pts, np.arange(6890), toes)
    assert lx[0] > 0.99 and lz[2] > 0.99 and abs(ly[1]) > 0.99


def test_align_world_is_heading_invariant():
    from rfsim.align_general import align_world, rot_z
    rng = np.random.default_rng(5)
    T, N = 4, 6890
    verts = rng.normal(size=(T, N, 3)) * 0.05
    parts = {"left_thigh_idx": np.arange(0, 100), "left_foot_idx": np.arange(100, 150),
             "right_thigh_idx": np.arange(200, 300), "right_foot_idx": np.arange(300, 350),
             "hip_idx": np.arange(400, 450)}
    verts[:, :150, 1] += 0.2          # left side is +y
    verts[:, 200:350, 1] -= 0.2
    a, _ = align_world(verts, parts)
    b, _ = align_world(verts @ rot_z(1.234).T + np.array([1.0, -2.0, 0.5]), parts)
    assert np.allclose(a, b, atol=1e-9)
    left = a[:, :150].mean(axis=(0, 1)) - a[:, 200:350].mean(axis=(0, 1))
    assert left[1] > 0 and abs(left[0]) < 1e-9


def test_period_from_signal():
    from rfsim.align_general import estimate_period_frames
    t = np.arange(600)
    assert abs(estimate_period_frames(np.sin(2 * np.pi * t / 60.0)) - 60) < 1.5


def test_augment_keeps_floor_and_shape():
    from rfsim.augment import random_augment
    from rfsim.config import SimConfig
    rng = np.random.default_rng(6)
    verts = rng.uniform(0, 1, size=(5, 100, 3))
    verts[..., 2] -= verts[..., 2].min()
    t = np.linspace(0, 1, 5)
    t2, v2, cfg2, p = random_augment(t, verts, SimConfig(), rng)
    assert v2.shape == verts.shape and np.isclose(t2[-1], 1 / p["speed"])
    assert abs(v2[..., 2].min()) < 1e-9
    assert len(cfg2.links) == 3
