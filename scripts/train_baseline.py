"""Paper baseline: 33 features per repetition + linear softmax classifier.

Cross-validation holds out whole clips (all augmented copies of a test clip stay out of
training). Reports accuracy per repetition and per activity period (mean of the
repetition probabilities of one recording).

Usage:
    python scripts/train_baseline.py --data outputs/simset --out outputs/baseline
"""

import argparse
from pathlib import Path

import numpy as np

from rfsim.baseline import grouped_cv
from rfsim.dataset import load_samples, repetition_table


def confusion_md(cm, classes):
    rows = ["| true \\ pred | " + " | ".join(classes) + " |", "| --- " * (len(classes) + 1) + "|"]
    for c, r in zip(classes, cm):
        rows.append(f"| {c} | " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs/baseline")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--C", type=float, default=1.0)
    args = ap.parse_args()

    samples = load_samples(args.data)
    X, y, clips, keys = repetition_table(samples)
    print(f"{len(samples)} recordings, {len(np.unique(clips))} clips, {len(y)} repetitions")
    r = grouped_cv(X, y, clips, keys, n_splits=args.folds, C=args.C)
    classes = list(r["classes"])
    text = (f"# Baseline (paper features + linear classifier)\n\n"
            f"Clips held out: {r['n_splits']}-fold, by clip. Repetitions: {r['n_reps']}. "
            f"Periods: {r['n_periods']}.\n\n"
            f"- Accuracy per repetition: **{r['rep_acc']:.3f}**\n"
            f"- Accuracy per period: **{r['period_acc']:.3f}**\n\n"
            f"## Confusion (repetitions)\n\n{confusion_md(r['rep_confusion'], classes)}\n")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline_report.md").write_text(text)
    np.savez(out / "baseline_features.npz", X=X, y=y, clips=clips, keys=keys)
    print(text)


if __name__ == "__main__":
    main()
