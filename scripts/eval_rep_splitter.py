"""Test the repetition splitter against MM-Fi's hand-marked repetitions.

MM-Fi marks the start and end frame of every repetition (``MMFi_action_segments.csv``).
Two splitters are tested on the same recordings:

- ``wifi``: from the real WiFi spectrograms alone (``rf_repetitions``; used for real test data)
- ``keypoints``: from the 3-D body keypoints (``mesh_repetitions``; the same code that cuts
  simulated training clips, here on MM-Fi's ground-truth skeleton instead of a mesh)

Scores per action: median period error, repetition-count error, off-by-one accuracy
(share of recordings whose count is within 1 of the marked count, the usual
repetition-counting metric), and boundary F1 (a found boundary counts when it is
within ``--tol`` s of a marked one).

Usage:
    python scripts/eval_rep_splitter.py --mmfi-dir PATH/MMFi --segments PATH/MMFi_action_segments.csv \
        --out outputs/rep_splitter
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from rfsim.io_mmfi import (ACTIONS, CLASS_MAP, CSI_FS, FRAME_FS, csi_spectrograms, iter_sequences, load_csi,
                           load_ground_truth, load_segments, segments_to_times)
from rfsim.segment import boundaries, boundary_scores, mesh_repetitions, rf_repetitions


def inner(reps):
    """Boundaries between repetitions (the first start and last end of a recording are not marked cuts)."""
    b = boundaries(reps)
    return b[1:-1] if len(b) > 2 else np.array([])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mmfi-dir", required=True)
    ap.add_argument("--segments", required=True)
    ap.add_argument("--out", default="outputs/rep_splitter")
    ap.add_argument("--actions", default=",".join(sorted(CLASS_MAP)), help="comma list, or 'all'")
    ap.add_argument("--sources", default="wifi,keypoints")
    ap.add_argument("--tol", type=float, default=0.3)
    args = ap.parse_args()
    actions = set(ACTIONS) if args.actions == "all" else set(args.actions.split(","))
    sources = args.sources.split(",")
    gt_all = load_segments(args.segments)

    res = defaultdict(list)            # (source, action) -> list of per-recording dicts
    for env, subj, act, folder in iter_sequences(args.mmfi_dir, actions):
        segs = gt_all.get((env, subj, act))
        if segs is None:
            continue
        gt = segments_to_times(segs)
        gt_period = float(np.median([b - a for a, b in gt]))
        for src in sources:
            try:
                if src == "wifi":
                    sp, F, T = csi_spectrograms(load_csi(folder))
                    reps, period = rf_repetitions(sp, T, CSI_FS)
                else:
                    kp = load_ground_truth(folder)
                    t = np.arange(len(kp)) / FRAME_FS
                    reps, period = mesh_repetitions(t, kp)
            except FileNotFoundError:
                continue
            s = boundary_scores(inner(reps), inner(gt), args.tol)
            s.update(period_err=abs(period - gt_period) / gt_period if np.isfinite(period) else np.nan,
                     count_err=abs(len(reps) - len(gt)) / len(gt),
                     obo=float(abs(len(reps) - len(gt)) <= 1))
            res[(src, act)].append(s)
        print(f"{env}/{subj}/{act} done", flush=True)

    rows = [f"# Repetition splitter vs MM-Fi marked repetitions\n\nBoundary tolerance: {args.tol} s.\n",
            "| Source | Action | Recordings | Median period error | Median count error | Off-by-one acc. | "
            "Boundary F1 | Boundary MAE (s) |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for src in sources:
        for act in sorted(actions):
            r = res.get((src, act))
            if not r:
                continue
            m = lambda k: float(np.nanmedian([x[k] for x in r]))
            mean = lambda k: float(np.mean([x[k] for x in r]))
            rows.append(f"| {src} | {act} {ACTIONS[act]} | {len(r)} | {m('period_err'):.0%} | {m('count_err'):.0%} | "
                        f"{mean('obo'):.0%} | {mean('f1'):.2f} | {m('mae_s'):.2f} |")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rep_splitter_report.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
