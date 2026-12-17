"""Deep classifier on short spectrogram windows (new in rfsim).

Differences from the paper's baseline:

* No repetition cutting. The model sees fixed windows (default 2 s, hop 0.5 s) of the
  3 link spectrograms. A recording is classified by the mean probability of its windows.
* Input is the spectrogram shape, not its power: each time column is divided by its
  sum, then the log is taken. Real and simulated WiFi differ a lot in power, but much
  less in how the energy spreads over Doppler frequency (the same idea as the
  paper's quantile features).
* Training-time changes that make simulated data look more like real data: a random
  noise floor, random masking of frequency bands and time spans, and random time shifts.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class WindowSpec:
    win_s: float = 2.0
    hop_s: float = 0.5
    time_pool: int = 4      # 200 Hz columns -> 50 Hz
    freq_pool: int = 2      # 100 bins of 1 Hz -> 50 bins of 2 Hz


def pool(sp: np.ndarray, tp: int, fp: int) -> np.ndarray:
    """Mean-pool (L, F, K) by fp along frequency and tp along time (drops the remainder)."""
    L, F, K = sp.shape
    sp = sp[:, :F - F % fp, :K - K % tp]
    return sp.reshape(L, F // fp, fp, K // tp, tp).mean(axis=(2, 4))


def make_windows(samples, spec: WindowSpec = WindowSpec()):
    """Cut every sample into windows. Returns X (N, L, F', W) float16, labels, clips, keys."""
    X, y, clips, keys = [], [], [], []
    for s in samples:
        p = pool(s.sp, spec.time_pool, spec.freq_pool)
        f = s.fs / spec.time_pool
        w, h = int(round(spec.win_s * f)), max(1, int(round(spec.hop_s * f)))
        for a in range(0, p.shape[-1] - w + 1, h):
            X.append(p[:, :, a:a + w].astype(np.float16))
            y.append(s.label)
            clips.append(s.group)
            keys.append(s.key)
    return np.stack(X), np.asarray(y), np.asarray(clips), np.asarray(keys)


def shape_input(x: torch.Tensor, eps: float = 1e-2) -> torch.Tensor:
    """(B, L, F, W) magnitudes -> log of the per-column energy distribution."""
    x = x.float().clamp_min(0)
    col = x.sum(dim=2, keepdim=True)                               # (B, L, 1, W)
    ref = col.mean(dim=3, keepdim=True)                            # (B, L, 1, 1)
    p = x / (col + eps * ref + 1e-12)
    return torch.log(p + 1e-4)


def augment_batch(x: torch.Tensor, g: torch.Generator, noise=(0.0, 0.3), max_fmask=6, max_tmask=12):
    """Random noise floor, one frequency mask and one time mask per example (in place on a copy)."""
    x = x.float().clone()
    B, L, F, W = x.shape
    level = torch.empty(B, 1, 1, 1).uniform_(*noise, generator=g)
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = x + level * mean * torch.rand(x.shape, generator=g)
    for i in range(B):
        f0 = int(torch.randint(0, F, (1,), generator=g))
        fw = int(torch.randint(0, max_fmask + 1, (1,), generator=g))
        x[i, :, f0:f0 + fw, :] = 0
        t0 = int(torch.randint(0, W, (1,), generator=g))
        tw = int(torch.randint(0, max_tmask + 1, (1,), generator=g))
        x[i, :, :, t0:t0 + tw] = 0
    shift = int(torch.randint(-W // 8, W // 8 + 1, (1,), generator=g))
    return torch.roll(x, shift, dims=3)


class SpecCNN(nn.Module):
    """Small 2-D CNN. Links are input channels; frequency and time are the image axes."""

    def __init__(self, n_links: int, n_classes: int, width: int = 24, dropout: float = 0.3):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(n_links, width), block(width, 2 * width), block(2 * width, 4 * width))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(4 * width, n_classes))

    def embed(self, x):
        """Pooled feature vector (B, 4 * width)."""
        return self.head[:2](self.features(shape_input(x)))

    def classify(self, z):
        return self.head[2:](z)

    def forward(self, x):
        return self.classify(self.embed(x))


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def train(X, y_idx, n_classes, epochs=30, batch=128, lr=2e-3, weight_decay=1e-3, seed=0, augment=True,
          log=print, device="cpu", X_target=None, dann_weight=1.0):
    """Train a SpecCNN on windows X (N, L, F, W). Classes are balanced by loss weights.

    A class with no training windows gets weight 0 (a large weight would make the
    smoothed loss favour predicting it).

    ``X_target``: optional unlabeled windows of the target domain (real WiFi). Then the model is
    trained domain-adversarially (DANN, Ganin et al. 2016): a small domain head tries to tell
    source from target through a gradient-reversal layer, which pushes the features to look the
    same in both domains. Its weight ramps up from 0 to ``dann_weight`` over training.
    """
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = SpecCNN(X.shape[1], n_classes).to(device)
    dom = None
    if X_target is not None:
        dom = nn.Sequential(nn.Linear(model.head[3].in_features, 64), nn.ReLU(), nn.Linear(64, 1)).to(device)
        Xg = torch.from_numpy(X_target)
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(np.asarray(y_idx, np.int64))
    counts = torch.bincount(yt, minlength=n_classes).float()
    present = counts > 0
    weight = torch.zeros(n_classes)
    weight[present] = counts.sum() / (int(present.sum()) * counts[present])
    loss_fn = nn.CrossEntropyLoss(weight=weight.to(device), label_smoothing=0.05 if bool(present.all()) else 0.0)
    params = list(model.parameters()) + (list(dom.parameters()) if dom is not None else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss()
    steps = epochs * int(np.ceil(len(Xt) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        total, correct, n = 0.0, 0, 0
        for s in range(0, len(Xt), batch):
            idx = perm[s:s + batch]
            xb, yb = Xt[idx], yt[idx]
            if augment:
                xb = augment_batch(xb, g)
            xb, yb = xb.to(device), yb.to(device)
            if dom is None:
                out = model(xb)
                loss = loss_fn(out, yb)
            else:
                tidx = torch.randint(0, len(Xg), (len(idx),), generator=g)
                xt = Xg[tidx]
                if augment:
                    xt = augment_batch(xt, g)
                z = model.embed(torch.cat([xb, xt.to(device)]))
                out = model.classify(z[:len(idx)])
                p = (ep * len(Xt) + s) / (epochs * len(Xt))
                lam = dann_weight * (2.0 / (1.0 + np.exp(-10 * p)) - 1.0)
                d = dom(_GradReverse.apply(z, lam)).squeeze(1)
                dl = torch.cat([torch.zeros(len(idx)), torch.ones(len(tidx))]).to(device)
                loss = loss_fn(out, yb) + bce(d, dl)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
            correct += int((out.argmax(1) == yb).sum())
            n += len(idx)
        if log and (ep == 0 or (ep + 1) % 5 == 0 or ep == epochs - 1):
            log(f"  epoch {ep + 1:3d}/{epochs}  loss {total / n:.3f}  train acc {correct / n:.3f}")
    return model


@torch.no_grad()
def predict_proba(model, X, batch=512) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    out = [torch.softmax(model(torch.from_numpy(X[s:s + batch]).to(dev)), dim=1).cpu() for s in range(0, len(X), batch)]
    return torch.cat(out).numpy()
