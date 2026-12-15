"""Simulate WiFi spectrograms for the IMWUT 2020 sample videos.

Usage:
    python scripts/simulate_imwut_samples.py --imwut-dir PATH/IMWUT20_DataAndCodes --out outputs
"""

import argparse
import time
from pathlib import Path

import numpy as np

from rfsim.body_parts import load_body_parts
from rfsim.config import SimConfig
from rfsim.io_imwut import ACTIVITIES, load_video
from rfsim.pipeline import simulate_video


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--imwut-dir", required=True, help="folder of the original IMWUT 2020 release")
    ap.add_argument("--out", default="outputs/spectrograms")
    ap.add_argument("--activities", type=int, nargs="*", default=sorted(ACTIVITIES))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    parts = load_body_parts(Path(args.imwut_dir) / "MeshInfoMatFiles")
    for aid in args.activities:
        cls, _, videos = ACTIVITIES[aid]
        # same body parts as the paper code: legs are used only for the lateral lunge
        scale = (1, 1, 1, 1) if aid == 5 else (1, 1, 0, 0)
        cfg = SimConfig(body_part_scale=scale)
        for vid in videos:
            t0 = time.time()
            video = load_video(args.imwut_dir, aid, vid)
            res = simulate_video(video, parts, cfg, workers=args.workers)
            out = Path(args.out) / cls
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / f"vid-{vid}.npz", **res)
            print(f"{cls} v-{vid}: {len(video.t)} frames, {len(res['tq'])} samples, "
                  f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
