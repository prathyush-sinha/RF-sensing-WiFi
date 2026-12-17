"""Compare WiFi simulated from GVHMR meshes with WiFi from the paper's HMR meshes.

Both use the same videos (the IMWUT 2020 samples) and the same time window.
- Paper: HMR meshes + per-activity alignment (MATLAB spectrograms in the release).
- New:   GVHMR world-grounded meshes + one general alignment (rfsim.align_general).

Usage:
    python scripts/compare_gvhmr_vs_paper.py --imwut-dir PATH/IMWUT20_DataAndCodes \
        --gvhmr-dir PATH/meshes --out outputs/gvhmr_vs_paper --workers 16
"""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter

from rfsim.align_general import align_world, body_extent_signal, estimate_period_frames
from rfsim.alignment import estimate_period
from rfsim.body_parts import load_body_parts
from rfsim.config import SimConfig
from rfsim.io_imwut import ACTIVITIES, frame_time, load_video
from rfsim.io_mesh import load_sequence
from rfsim.pipeline import simulate_sequence
from rfsim.spectrogram import quantile_curve

LABEL_TO_ID = {"lateral_lunge": 5, "sit_up": 9, "stiff_leg_deadlift": 10}
LINKS = ("x", "y", "z")


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def raw_times(folder: Path, pattern: str) -> np.ndarray:
    return np.array(sorted(frame_time(p.name) for p in folder.glob(pattern)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--imwut-dir", required=True)
    ap.add_argument("--gvhmr-dir", required=True, help="folder with <label>/<video>.npz")
    ap.add_argument("--out", default="outputs/gvhmr_vs_paper")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-seconds", type=float, default=None, help="only simulate the first N s (quick test)")
    args = ap.parse_args()
    imwut = Path(args.imwut_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = load_body_parts(imwut / "MeshInfoMatFiles")

    rows = ["| Activity | Video | Frames used | Period, paper box (frames) | Period, GVHMR mesh (frames) | "
            "Pearson r (x / y / z) | Cosine sim. 0.5-quantile (x / y / z) |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    cos_all = []
    for npz in sorted(Path(args.gvhmr_dir).glob("*/*.npz")):
        label, vname = npz.parent.name, npz.stem              # e.g. sit_up, v-6
        aid = LABEL_TO_ID[label]
        cls, cat, _ = ACTIVITIES[aid]
        vid = vname[2:]
        # absolute times: first video frame, and the span of the paper's meshes
        t_v0 = raw_times(imwut / "video_frames" / cls / vname, "*.jpg")[0]
        t_m = raw_times(imwut / "video_meshes" / cls / f"{vname}_mat_mesh", "*.mat")
        seq = load_sequence(npz)
        t_abs = t_v0 + seq.t
        keep = (t_abs >= t_m[0] - 1e-6) & (t_abs <= t_m[-1] + 1e-6)
        t, verts = t_abs[keep] - t_m[0], seq.verts[keep]
        if args.max_seconds:
            sel = t <= args.max_seconds
            t, verts = t[sel], verts[sel]

        gen, info = align_world(verts, parts)
        scale = (1, 1, 1, 1) if aid == 5 else (1, 1, 0, 0)
        res = simulate_sequence(t, gen, parts, SimConfig(body_part_scale=scale), workers=args.workers)
        np.savez_compressed(out / f"{label}_{vname}.npz", **res)

        video = load_video(imwut, aid, vid)
        bh = video.boxes[:, 2] - video.boxes[:, 0]
        bw = video.boxes[:, 3] - video.boxes[:, 1]
        p_paper = estimate_period(bh if cat == 1 else (bh - bw if cat == 2 else bw))
        p_gvhmr = estimate_period_frames(body_extent_signal(verts))

        m = loadmat(imwut / "simulated_spectrograms" / cls / f"vid-{vid}.mat")
        F = m["F"].ravel().astype(float)
        fig, axes = plt.subplots(3, 2, figsize=(12, 7), sharex=True, sharey=True)
        rs, cs = [], []
        for li, name in enumerate(LINKS):
            a = np.asarray(m["sp_all"][li, 0], float)
            b = res["sp"][li]
            k = min(a.shape[1], b.shape[1])
            a, b = a[:, :k], b[:, :k]
            rs.append(np.corrcoef(a.ravel(), b.ravel())[0, 1])
            cs.append(cosine(quantile_curve(a, F, 0.5), quantile_curve(b, F, 0.5)))
            T = m["T"].ravel()[:k]
            for col, (s, title) in enumerate(((a, "Paper: HMR + per-activity alignment"),
                                              (b, "rfsim: GVHMR + general alignment"))):
                ax = axes[li, col]
                ax.pcolormesh(T, F, gaussian_filter(s, 2), shading="auto", cmap="jet",
                              vmin=0, vmax=gaussian_filter(s, 2).max())
                ax.set_title(f"{title}, link {name}", fontsize=9)
                ax.set_ylabel("Freq (Hz)")
        for ax in axes[-1]:
            ax.set_xlabel("Time (s)")
        fig.suptitle(f"{cls}, video {vid}")
        fig.tight_layout()
        fig.savefig(out / f"gvhmr_vs_paper_{label}_{vname}.png", dpi=90)
        plt.close(fig)
        cos_all += cs
        rows.append(f"| {cls} | {vid} | {len(t)} | {p_paper:.1f} | {p_gvhmr:.1f} | "
                    + " / ".join(f"{x:.2f}" for x in rs) + " | " + " / ".join(f"{x:.2f}" for x in cs) + " |")
        print(rows[-1], flush=True)
    rows.append(f"\nMean cosine similarity of the 0.5-quantile curves: {np.mean(cos_all):.3f} "
                f"(min {np.min(cos_all):.2f}, max {np.max(cos_all):.2f}).")
    (out / "gvhmr_vs_paper.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
