"""Tests for the MM-Fi reader (synthetic files with the MM-Fi layout)."""

import numpy as np
from scipy.io import savemat

from rfsim.io_mmfi import CLASS_MAP, csi_spectrograms, iter_sequences, load_csi


def _write_action(folder, n_frames=30, f_mod=12.0):
    d = folder / "wifi-csi"
    d.mkdir(parents=True)
    t = np.arange(n_frames * 10) / 100.0
    amp = 1.0 + 0.2 * np.cos(2 * np.pi * f_mod * t)                 # (samples,)
    amp = np.broadcast_to(amp[:, None, None], (len(t), 3, 114)).copy()
    amp[5, 1, 7] = np.inf                                         # MM-Fi has -inf/inf values
    for k in range(n_frames):
        frame = np.moveaxis(amp[k * 10:(k + 1) * 10], 0, -1)       # (3, 114, 10)
        savemat(d / f"frame{k + 1:03d}.mat", {"CSIamp": frame})
    return amp


def test_load_csi_order_and_fill(tmp_path):
    act = tmp_path / "E01" / "S01" / "A12"
    amp = _write_action(act)
    got = load_csi(act)
    assert got.shape == (300, 3, 114)
    assert np.all(np.isfinite(got))
    assert np.allclose(got[:5, 0, 0], amp[:5, 0, 0])
    assert np.isclose(got[5, 1, 7], 0.5 * (amp[4, 1, 7] + amp[6, 1, 7]))
    assert [a for *_, a, _ in iter_sequences(tmp_path)] == ["A12"]


def test_csi_spectrogram_peak(tmp_path):
    act = tmp_path / "E01" / "S01" / "A12"
    _write_action(act, f_mod=12.0)
    sp, F, T = csi_spectrograms(load_csi(act))
    assert sp.shape[:2] == (3, 50) and F[-1] == 50
    assert F[np.argmax(sp[0].mean(axis=1))] == 12.0


def test_class_map_codes():
    assert CLASS_MAP["A12"] == "squat" and CLASS_MAP["A26"] == "jump_up"
    assert len(set(CLASS_MAP.values())) == 8


def _fake_parts(n):
    """Body-part index sets for a synthetic point cloud (not SMPL)."""
    idx = np.arange(n)
    q = np.array_split(idx, 4)
    return {"noarm": idx, "noarm_head_idx": q[0], "noarm_torso_idx": q[1],
            "noarm_left_leg_idx": q[2], "noarm_right_leg_idx": q[3],
            "left_thigh_idx": q[2][:10], "left_foot_idx": q[2][-10:],
            "right_thigh_idx": q[3][:10], "right_foot_idx": q[3][-10:], "hip_idx": q[1][:10]}


def test_simulate_clip_mmfi_layout(tmp_path):
    import rfsim.born as born
    from rfsim.config import mmfi_config, random_mmfi_config
    from rfsim.dataset import load_samples, simulate_clip
    from rfsim.io_mesh import MeshSequence

    rng = np.random.default_rng(0)
    n = 400
    base = rng.normal(0, 1, (n, 3))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    base = base * [0.2, 0.15, 0.8] + [0, 0, 0.9]               # a standing ellipsoid
    base[np.array_split(np.arange(n), 4)[2], 1] += 0.1          # left half to +y
    base[np.array_split(np.arange(n), 4)[3], 1] -= 0.1
    t = np.arange(30) / 15.0                                    # 2 s at 15 fps
    bob = 0.1 * np.sin(2 * np.pi * 1.0 * t)
    verts = base[None] + np.stack([0 * t, 0 * t, bob], 1)[:, None, :]
    parts = _fake_parts(n)
    assert set(born.PART_KEYS) <= set(parts)
    seq = MeshSequence(t=t, verts=verts, label="squat")
    simulate_clip(seq, "clip1", parts, mmfi_config(), tmp_path, n_copies=1, cfg_sampler=random_mmfi_config)
    s = load_samples(tmp_path)
    assert len(s) == 2 and all(x.fs == 100.0 and x.sp.shape[:2] == (3, 50) for x in s)


def test_load_segments_and_times(tmp_path):
    from rfsim.io_mmfi import load_segments, segments_to_times
    p = tmp_path / "seg.csv"
    p.write_text("Environment,Student,Action,Segments\nE01,S01,A12,1-15; 16-35; 36-59\n")
    segs = load_segments(p)[("E01", "S01", "A12")]
    assert segs.tolist() == [[1, 15], [16, 35], [36, 59]]
    assert segments_to_times(segs)[1] == (1.5, 3.5)


def test_boundary_scores():
    from rfsim.segment import boundary_scores
    r = boundary_scores([0.0, 1.1, 2.5, 9.0], [0.0, 1.0, 2.0, 3.0], tol=0.3)
    assert r["precision"] == 0.5 and r["recall"] == 0.5
    assert abs(r["mae_s"] - 0.05) < 1e-9


def test_compare_joints_recovers_similarity():
    from rfsim.kp_compare import H36M_TO_SMPLX, compare_joints
    rng = np.random.default_rng(0)
    pred = rng.normal(0, 0.3, (20, 22, 3))
    gt = np.zeros((20, 17, 3))
    a = 0.7
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    for h, s in H36M_TO_SMPLX.items():
        gt[:, h] = 1.1 * pred[:, s] @ R.T + [0.5, -1, 2]
    r = compare_joints(pred, gt)
    assert r["mpjpe_seq"] < 1e-9 and r["pa_mpjpe"] < 1e-9 and not r["swapped"]
