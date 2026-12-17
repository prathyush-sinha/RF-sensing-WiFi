"""Check GVHMR meshes from MM-Fi videos against MM-Fi's 3-D ground-truth keypoints.

For each recording: joint error (13 joints, see ``rfsim.kp_compare``) and the repetition
period from the mesh vs from the ground-truth keypoints.

Usage:
    python scripts/compare_gvhmr_mmfi.py --gvhmr-dir ../outputs/mmfi/meshes --mmfi-dir ../data/mmfi/raw \
        --out ../outputs/mmfi/gvhmr_check
"""

import argparse
from pathlib import Path

import numpy as np

from rfsim.align_general import body_extent_signal
from rfsim.io_mesh import load_sequence
from rfsim.io_mmfi import FRAME_FS, load_ground_truth
from rfsim.kp_compare import compare_joints
from rfsim.segment import mesh_repetitions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gvhmr-dir", required=True, help="<label>/<env>_<subject>_<action>.npz")
    ap.add_argument("--mmfi-dir", required=True)
    ap.add_argument("--out", default="outputs/gvhmr_check")
    args = ap.parse_args()
    rows = ["| Recording | Label | Frames | Joint error, whole sequence (mm) | Joint error, per frame (mm) | "
            "L/R swapped | Period GVHMR / keypoints (s) |", "| --- | --- | --- | --- | --- | --- | --- |"]
    errs = []
    for f in sorted(Path(args.gvhmr_dir).glob("*/*.npz")):
        env, subj, act = f.stem.split("_")
        seq = load_sequence(f)
        if "joints" not in seq.meta:
            print(f"skip {f}: no joints (old export)")
            continue
        gt = load_ground_truth(Path(args.mmfi_dir) / env / subj / act)
        r = compare_joints(seq.meta["joints"], gt)
        _, p_mesh = mesh_repetitions(seq.t, seq.verts)
        _, p_gt = mesh_repetitions(np.arange(len(gt)) / FRAME_FS, gt)
        errs.append((r["mpjpe_seq"], r["pa_mpjpe"]))
        rows.append(f"| {f.stem} | {f.parent.name} | {r['frames']} | {1000 * r['mpjpe_seq']:.0f} | "
                    f"{1000 * r['pa_mpjpe']:.0f} | {'yes' if r['swapped'] else 'no'} | {p_mesh:.2f} / {p_gt:.2f} |")
        print(rows[-1], flush=True)
    if errs:
        e = np.array(errs) * 1000
        rows.append(f"\nMean joint error: {e[:, 0].mean():.0f} mm (whole sequence), {e[:, 1].mean():.0f} mm (per frame).")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gvhmr_vs_mmfi_keypoints.md").write_text("# GVHMR (10 fps video) vs MM-Fi 3-D keypoints\n\n" + "\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
