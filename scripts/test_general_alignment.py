"""Check the general alignment on the IMWUT sample videos.

For each video: take the paper-aligned mesh as ground truth, turn it by a random
heading and move it, then run ``align_world`` and simulate WiFi again.
Compare the result with the spectrograms of the paper's per-activity rules.

Usage:
    python scripts/test_general_alignment.py --imwut-dir PATH --ref outputs/spectrograms --out outputs/general_alignment
"""

import argparse
from pathlib import Path

import numpy as np

from rfsim.align_general import align_world, body_extent_signal, estimate_period_frames, rot_z
from rfsim.alignment import align, estimate_period
from rfsim.body_parts import load_body_parts
from rfsim.config import SimConfig
from rfsim.io_imwut import ACTIVITIES, load_video
from rfsim.pipeline import simulate_sequence
from rfsim.spectrogram import quantile_curve


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--imwut-dir", required=True)
    ap.add_argument("--ref", default="outputs/spectrograms")
    ap.add_argument("--out", default="outputs/general_alignment")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    parts = load_body_parts(Path(args.imwut_dir) / "MeshInfoMatFiles")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = ["| Activity | Video | Heading added (deg) | Heading difference vs. paper rule (deg) | Period, paper (frames) | Period, mesh-only (frames) | "
            "Pearson r (x / y / z) | Cosine sim. 0.5-quantile (x / y / z) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for aid in sorted(ACTIVITIES):
        cls, cat, videos = ACTIVITIES[aid]
        scale = (1, 1, 1, 1) if aid == 5 else (1, 1, 0, 0)
        cfg = SimConfig(body_part_scale=scale)
        for vid in videos:
            video = load_video(args.imwut_dir, aid, vid)
            ref_verts, _ = align(video, parts)
            yaw = rng.uniform(-180, 180)
            shift = np.array([rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-1, 1)])
            world = ref_verts @ rot_z(np.radians(yaw)).T + shift
            gen, info = align_world(world, parts)
            # how far the paper-aligned body's left direction is from +y
            _, info_ref = align_world(ref_verts, parts)
            diff = (info_ref["heading_deg"] - 90 + 180) % 360 - 180

            box_sig = (video.boxes[:, 2] - video.boxes[:, 0]) if cat == 1 else (
                (video.boxes[:, 2] - video.boxes[:, 0]) - (video.boxes[:, 3] - video.boxes[:, 1]) if cat == 2
                else video.boxes[:, 3] - video.boxes[:, 1])
            p_paper = estimate_period(box_sig)
            p_mesh = estimate_period_frames(body_extent_signal(ref_verts))

            res = simulate_sequence(video.t, gen, parts, cfg, workers=args.workers)
            np.savez_compressed(out / f"{cls.replace(' ', '_')}_v{vid}.npz", **res)
            ref = np.load(Path(args.ref) / cls / f"vid-{vid}.npz")
            rs, cs = [], []
            for li in range(3):
                a, b = ref["sp"][li], res["sp"][li]
                k = min(a.shape[1], b.shape[1])
                a, b = a[:, :k], b[:, :k]
                rs.append(np.corrcoef(a.ravel(), b.ravel())[0, 1])
                cs.append(cosine(quantile_curve(a, ref["F"], 0.5), quantile_curve(b, ref["F"], 0.5)))
            rows.append(f"| {cls} | {vid} | {yaw:.0f} | {diff:.1f} | {p_paper:.1f} | {p_mesh:.1f} | "
                        + " / ".join(f"{x:.2f}" for x in rs) + " | " + " / ".join(f"{x:.2f}" for x in cs) + " |")
            print(rows[-1], flush=True)
    (out / "general_alignment.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
