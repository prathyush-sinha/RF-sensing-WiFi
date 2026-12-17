"""Turn MM-Fi's anonymized RGB frames (inside ``all_images.zip``) into one mp4 per recording.

Frames are read straight from the zip (no unzip). The output is
``<out>/<label>/<env>_<subject>_<action>.mp4`` at 10 fps, ready for the GVHMR notebook
(which uses the parent folder as the class label).

Usage:
    python scripts/mmfi_rgb_to_mp4.py --zip ../data/mmfi/all_images.zip --out ../data/mmfi/videos
"""

import argparse
import re
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from rfsim.io_mmfi import CLASS_MAP, FRAME_FS

PATTERN = re.compile(r"(E\d\d)/(S\d\d)/(A\d\d)/rgb/frame(\d+)\.png$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--actions", default=",".join(sorted(CLASS_MAP)))
    ap.add_argument("--fps", type=float, default=FRAME_FS)
    args = ap.parse_args()
    actions = set(args.actions.split(","))
    t0 = time.time()
    with zipfile.ZipFile(args.zip) as z:
        seqs = defaultdict(list)
        for info in z.infolist():
            m = PATTERN.search(info.filename)
            if m and m.group(3) in actions:
                seqs[m.groups()[:3]].append((int(m.group(4)), info))
        print(f"{len(seqs)} recordings", flush=True)
        for i, ((env, subj, act), frames) in enumerate(sorted(seqs.items()), 1):
            dst = Path(args.out) / CLASS_MAP.get(act, act) / f"{env}_{subj}_{act}.mp4"
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            writer = None
            for _, info in sorted(frames, key=lambda f: f[0]):
                img = cv2.imdecode(np.frombuffer(z.read(info), np.uint8), cv2.IMREAD_COLOR)
                if writer is None:
                    h, w = img.shape[:2]
                    tmp = dst.with_suffix(".part.mp4")
                    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                writer.write(img)
            writer.release()
            tmp.replace(dst)
            if i % 20 == 0:
                print(f"  {i}/{len(seqs)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
