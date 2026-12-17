"""Tests for repetition cutting, the paper's features and the two classifiers."""

import numpy as np
import pytest

from rfsim.baseline import fuse, grouped_cv, oversample
from rfsim.features import feature_names, paper_features, quantile_histogram, slice_columns
from rfsim.segment import mesh_repetitions, rf_repetitions


def test_histogram_bins():
    q = np.array([1, 10, 10.5, 20, 25, 40, 41, 100])
    assert quantile_histogram(q).tolist() == [2, 2, 1, 1, 2]


def test_paper_features_tone():
    F = np.arange(1, 101, dtype=float)
    sp = np.zeros((3, 100, 400))
    sp[:, 14, :] = 1.0                                  # all energy at 15 Hz
    sp[2, 44, 200:] = 10.0                              # link z: second half at 45 Hz
    f = paper_features(sp, F, fs=200.0)
    assert f.shape == (33,) and len(feature_names()) == 33
    assert f[1] == 400 and f[6] == 400                  # link x, both quantiles: bin (10, 20]
    assert f[30] == 1.0 and f[31] == 1.0                # link z: asymmetry bits
    assert f[32] == pytest.approx(2.0)                  # duration


def test_slice_columns():
    T = np.arange(10) * 0.1
    sl = slice_columns(T, 0.2, 0.5)
    assert (sl.start, sl.stop) == (2, 6)


def _pulse_energy_sp(period_s=1.5, fs=200.0, n_rep=6, rest_s=0.5):
    """Spectrograms with one motion burst per repetition and a rest between bursts."""
    k = int(period_s * fs * n_rep)
    t = np.arange(k) / fs
    phase = (t % period_s) / period_s
    active = (phase > rest_s / period_s / 2) & (phase < 1 - rest_s / period_s / 2)
    env = np.where(active, np.sin(np.pi * (phase - 0.15) / 0.7) ** 2, 0.0) + 1e-3
    sp = np.ones((3, 100, k)) * env
    return sp, t


def test_rf_repetitions_period_and_count():
    sp, t = _pulse_energy_sp()
    reps, period = rf_repetitions(sp, t, 200.0)
    assert period == pytest.approx(1.5, abs=0.1)
    assert len(reps) >= 4
    assert all(abs((b - a) - 1.5) < 0.2 for a, b in reps)


def test_mesh_repetitions_dwell_pose():
    fps, period_s, n = 30.0, 1.5, 8
    t = np.arange(int(fps * period_s * n)) / fps
    phase = (t % period_s) / period_s
    # body is tall (rest) for a while, then squats down and back up
    h = 1.0 - 0.4 * np.where((phase > 0.25) & (phase < 0.75), np.sin(np.pi * (phase - 0.25) / 0.5), 0.0)
    rng = np.random.default_rng(0)
    base = rng.uniform(-0.5, 0.5, (200, 3))
    verts = base[None] * np.stack([np.ones_like(h), np.ones_like(h), h], 1)[:, None, :]
    reps, period = mesh_repetitions(t, verts)
    assert period == pytest.approx(period_s, abs=0.1)
    assert len(reps) >= n - 2
    # starts are in the rest pose (tall), i.e. not at the bottom of the squat
    starts = np.array([a for a, _ in reps])
    ph = (starts % period_s) / period_s
    assert np.all((ph < 0.3) | (ph > 0.7))


def test_oversample_and_fuse():
    rng = np.random.default_rng(0)
    X = np.arange(10)[:, None].astype(float)
    y = np.array(["a"] * 8 + ["b"] * 2)
    Xo, yo = oversample(X, y, rng)
    assert (yo == "a").sum() == (yo == "b").sum() == 8
    uk, p = fuse(np.array([[1, 0], [0, 1], [1, 0.0]]), np.array(["k1", "k1", "k2"]))
    assert uk.tolist() == ["k1", "k2"] and p[0].tolist() == [0.5, 0.5]


def test_grouped_cv_separable():
    rng = np.random.default_rng(0)
    X, y, g, k = [], [], [], []
    for c, mu in (("a", 0.0), ("b", 3.0), ("c", -3.0)):
        for clip in range(4):
            for rep in range(5):
                X.append(rng.normal(mu, 0.5, 33))
                y.append(c)
                g.append(f"{c}{clip}")
                k.append(f"{c}{clip}__c0")
    r = grouped_cv(np.array(X), np.array(y), np.array(g), np.array(k), n_splits=4)
    assert r["rep_acc"] > 0.95 and r["period_acc"] == 1.0


def test_deep_learns_two_bands():
    torch = pytest.importorskip("torch")
    from rfsim.deep import SpecCNN, predict_proba, train
    rng = np.random.default_rng(0)
    X = rng.random((80, 3, 20, 32)).astype(np.float16) * 0.1
    y = np.repeat([0, 1], 40)
    X[y == 0, :, 3:5, :] += 1.0                          # low Doppler band
    X[y == 1, :, 14:16, :] += 1.0                        # high Doppler band
    torch.set_num_threads(1)
    model = train(X, y, 2, epochs=8, batch=16, log=None)
    p = predict_proba(model, X)
    assert p.shape == (80, 2)
    assert np.mean(p.argmax(1) == y) > 0.9
    assert SpecCNN(3, 5)(torch.zeros(2, 3, 50, 100)).shape == (2, 5)


def test_same_clip_name_in_two_classes_stays_apart():
    from rfsim.dataset import Sample
    a = Sample(sp=None, F=None, T=None, fs=200.0, reps=None, label="sit_up", clip="v-6", copy=0)
    b = Sample(sp=None, F=None, T=None, fs=200.0, reps=None, label="deadlift", clip="v-6", copy=0)
    assert a.group != b.group and a.key != b.key


def test_group_folds_keep_every_class_in_training():
    from rfsim.baseline import group_folds
    y = np.repeat(["a", "b", "c"], 6)
    groups = np.array([f"{c}/v{i // 2}" for c, i in zip(y, list(range(6)) * 3)])   # 3 clips per class
    folds = group_folds(y, groups, n_splits=5)
    assert len(folds) == 3
    for tr, te in folds:
        assert set(y[tr]) == {"a", "b", "c"}
        assert not set(groups[tr]) & set(groups[te])
    with pytest.raises(ValueError):
        group_folds(y, np.array([f"{c}/only" for c in y]), n_splits=5)


def test_deep_absent_class_gets_no_weight():
    pytest.importorskip("torch")
    from rfsim.deep import predict_proba, train
    rng = np.random.default_rng(1)
    X = rng.random((60, 3, 20, 32)).astype(np.float16) * 0.1
    y = np.repeat([0, 1], 30)
    X[y == 0, :, 3:5, :] += 1.0
    X[y == 1, :, 14:16, :] += 1.0
    model = train(X, y, 3, epochs=6, batch=16, log=None)       # class 2 has no data
    p = predict_proba(model, X)
    assert np.mean(p.argmax(1) == y) > 0.9
