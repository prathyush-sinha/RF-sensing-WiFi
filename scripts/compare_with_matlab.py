"""Compare Python spectrograms with the MATLAB outputs of the IMWUT 2020 release.

Usage:
    python scripts/compare_with_matlab.py --imwut-dir PATH/IMWUT20_DataAndCodes \
        --py outputs/spectrograms --report outputs/validation
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter

from rfsim.io_imwut import ACTIVITIES
from rfsim.spectrogram import quantile_curve

LINKS = ("x", "y", "z")


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--imwut-dir", required=True)
    ap.add_argument("--py", default="outputs/spectrograms")
    ap.add_argument("--report", default="outputs/validation")
    args = ap.parse_args()
    rep = Path(args.report)
    rep.mkdir(parents=True, exist_ok=True)

    rows = ["| Activity | Video | Link | Pearson r | Rel. error | Cosine sim. of 0.5-quantile curves |",
            "| --- | --- | --- | --- | --- | --- |"]
    for aid in sorted(ACTIVITIES):
        cls, _, videos = ACTIVITIES[aid]
        for vid in videos:
            m = loadmat(Path(args.imwut_dir) / "simulated_spectrograms" / cls / f"vid-{vid}.mat")
            p = np.load(Path(args.py) / cls / f"vid-{vid}.npz")
            F = m["F"].ravel().astype(float)
            fig, axes = plt.subplots(3, 2, figsize=(12, 7), sharex=True, sharey=True)
            for li, name in enumerate(LINKS):
                a = np.asarray(m["sp_all"][li, 0], float)
                b = p["sp"][li]
                k = min(a.shape[1], b.shape[1])
                a, b = a[:, :k], b[:, :k]
                r = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
                rel = float(np.linalg.norm(a - b) / np.linalg.norm(a))
                q = cosine(quantile_curve(a, F, 0.5), quantile_curve(b, F, 0.5))
                rows.append(f"| {cls} | {vid} | {name} | {r:.3f} | {rel:.1e} | {q:.3f} |")
                T = m["T"].ravel()[:k]
                vmax = gaussian_filter(a, 2).max()
                for col, (s, title) in enumerate(((a, "MATLAB (original)"), (b, "Python (rfsim)"))):
                    ax = axes[li, col]
                    ax.pcolormesh(T, F, gaussian_filter(s, 2), shading="auto", cmap="jet", vmin=0, vmax=vmax)
                    ax.set_title(f"{title}, link {name}", fontsize=9)
                    ax.set_ylabel("Freq (Hz)")
            for ax in axes[-1]:
                ax.set_xlabel("Time (s)")
            fig.suptitle(f"{cls}, video {vid}")
            fig.tight_layout()
            fig.savefig(rep / f"{cls.replace(' ', '_')}_v{vid}.png", dpi=90)
            plt.close(fig)
    table = "\n".join(rows)
    (rep / "comparison.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
