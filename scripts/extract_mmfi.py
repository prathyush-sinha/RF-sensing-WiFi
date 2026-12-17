"""Extract only the needed parts of the MM-Fi zip files (no full unzip).

Works on the main release (``E01.zip`` .. ``E04.zip`` or ``MMFi_Dataset.zip``) and on
the anonymized RGB file (``all_images.zip``). A member is kept when its path contains
``E../S../A../`` with a wanted action, and its remaining path starts with a wanted part
(a modality folder such as ``wifi-csi`` or a file such as ``ground_truth.npy``).
Files that already exist with the same size are skipped, so a stopped run can resume.

Usage:
    python scripts/extract_mmfi.py --zip ../data/mmfi/E01.zip --out ../data/mmfi/raw \
        --parts wifi-csi,ground_truth.npy
"""

import argparse
import re
import shutil
import time
import zipfile
from pathlib import Path

from rfsim.io_mmfi import CLASS_MAP

PATTERN = re.compile(r"(E\d\d)/(S\d\d)/(A\d\d)/(.+)$")


def wanted(name: str, actions: set, parts: tuple):
    m = PATTERN.search(name)
    if not m or name.endswith("/"):
        return None
    env, subj, act, rest = m.groups()
    if act not in actions or not rest.startswith(parts):
        return None
    return Path(env, subj, act, rest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--actions", default=",".join(sorted(CLASS_MAP)), help="comma list, or 'all'")
    ap.add_argument("--parts", default="wifi-csi,ground_truth.npy")
    args = ap.parse_args()
    actions = {f"A{i:02d}" for i in range(1, 28)} if args.actions == "all" else set(args.actions.split(","))
    parts = tuple(args.parts.split(","))
    out = Path(args.out)
    for zp in args.zip:
        t0 = time.time()
        with zipfile.ZipFile(zp) as z:
            members = [(info, rel) for info in z.infolist() if (rel := wanted(info.filename, actions, parts))]
            print(f"{zp}: {len(members)} files to extract", flush=True)
            done = 0
            for k, (info, rel) in enumerate(members, 1):
                dst = out / rel
                if dst.exists() and dst.stat().st_size == info.file_size:
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f)
                done += 1
                if k % 5000 == 0:
                    print(f"  {k}/{len(members)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        print(f"{zp}: wrote {done} files in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
