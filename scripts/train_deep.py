"""Deep classifier (CNN on 2 s spectrogram windows), CPU.

Cross-validation holds out whole clips, as in ``train_baseline.py``. Reports accuracy
per window and per recording (mean of the window probabilities).

Usage:
    python scripts/train_deep.py --data outputs/simset --out outputs/deep --epochs 30 --threads 14
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from rfsim.baseline import first_per_key, fuse, group_folds
from rfsim.dataset import load_samples
from rfsim.deep import WindowSpec, make_windows, predict_proba, train


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs/deep")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--win", type=float, default=2.0)
    ap.add_argument("--hop", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    samples = load_samples(args.data)
    X, y, clips, keys = make_windows(samples, WindowSpec(win_s=args.win, hop_s=args.hop))
    classes = np.unique(y)
    yi = np.searchsorted(classes, y)
    folds = group_folds(y, clips, args.folds, args.seed)
    n_splits = len(folds)
    print(f"{len(samples)} recordings, {len(np.unique(clips))} clips, {len(y)} windows {X.shape[1:]}")
    proba = np.zeros((len(y), len(classes)))
    for f, (tr, te) in enumerate(folds, 1):
        print(f"fold {f}/{n_splits}: train {len(tr)}, test {len(te)} windows")
        model = train(X[tr], yi[tr], len(classes), epochs=args.epochs, seed=args.seed + f)
        proba[te] = predict_proba(model, X[te])
    win_acc = float(np.mean(proba.argmax(1) == yi))
    uk, fp = fuse(proba, keys)
    rec_acc = float(np.mean(fp.argmax(1) == first_per_key(yi, keys, uk)))
    cm = confusion_matrix(yi, proba.argmax(1), labels=range(len(classes)))
    rows = ["| true \\ pred | " + " | ".join(classes) + " |", "| --- " * (len(classes) + 1) + "|"]
    rows += [f"| {c} | " + " | ".join(str(v) for v in r) + " |" for c, r in zip(classes, cm)]
    text = (f"# Deep classifier (CNN on {args.win:g} s windows)\n\n"
            f"Clips held out: {n_splits}-fold, by clip. Windows: {len(y)}. Recordings: {len(uk)}.\n\n"
            f"- Accuracy per window: **{win_acc:.3f}**\n"
            f"- Accuracy per recording: **{rec_acc:.3f}**\n\n"
            f"## Confusion (windows)\n\n" + "\n".join(rows) + "\n")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "deep_report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
