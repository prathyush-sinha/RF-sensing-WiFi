"""Tests for the low-band processing, the split folds and the DANN training path."""

import sys
from pathlib import Path

import numpy as np

from rfsim.lowband import add_noise, hf_fraction, lowband_spectrograms, motion_stream

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

FS = 100.0


def _tone(f, n=3000, fs=FS):
    return np.sin(2 * np.pi * f * np.arange(n) / fs)


def test_lowband_peak_and_pca():
    # 114 subcarriers carry the same 0.8 Hz motion with different gains, plus a 40 Hz tone (out of band)
    rng = np.random.default_rng(0)
    gains = rng.uniform(0.5, 2.0, 114)
    x = 30 + np.outer(_tone(0.8), gains) + 0.5 * _tone(40)[:, None] + 0.01 * rng.standard_normal((3000, 114))
    sp, F, T = lowband_spectrograms([x, x[:, 0]], FS)
    assert sp.shape[:2] == (2, len(F))
    assert F[0] == 0.5 and F[-1] == 20.0
    for link in sp:
        assert F[np.argmax(link.mean(axis=1))] in (0.5, 1.0)   # 1 s window: 1 Hz resolution


def test_motion_stream_is_first_pc():
    rng = np.random.default_rng(1)
    s = _tone(1.5)
    x = np.outer(s, rng.uniform(1, 2, 20)) + 0.05 * rng.standard_normal((3000, 20))
    m = motion_stream(x, FS)
    assert abs(np.corrcoef(m, s)[0, 1]) > 0.95


def test_add_noise_reaches_target():
    rng = np.random.default_rng(2)
    clean = motion_stream(_tone(1.0) + 0.3 * _tone(2.3), FS)
    assert hf_fraction(clean, FS) < 0.01
    noisy = add_noise(clean, FS, 0.08, rng)
    assert abs(hf_fraction(noisy, FS) - 0.08) < 0.03
    assert add_noise(noisy, FS, 0.01, rng) is noisy            # already noisier: unchanged


def test_folds():
    from eval_splits import ROOMS, folds_for
    loro = folds_for("loro")
    assert list(loro) == ["room_E01", "room_E02", "room_E03", "room_E04"]
    assert set().union(*loro.values()) == {f"S{s:02d}" for s in range(1, 41)}
    assert folds_for("mmfi")["mmfi_S31-S40"] == ROOMS["E04"]


def test_dann_trains():
    from rfsim.deep import predict_proba, train
    rng = np.random.default_rng(3)
    X = rng.random((64, 3, 20, 50)).astype(np.float16)
    y = rng.integers(0, 3, 64)
    Xt = rng.random((32, 3, 20, 50)).astype(np.float16)
    net = train(X, y, 3, epochs=1, batch=16, log=None, X_target=Xt)
    p = predict_proba(net, Xt)
    assert p.shape == (32, 3) and np.allclose(p.sum(1), 1, atol=1e-5)
