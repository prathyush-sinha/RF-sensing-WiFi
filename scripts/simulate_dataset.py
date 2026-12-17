"""Build a simulated WiFi training set from mesh clips (CPU, many cores).

Input: a folder of mesh clips, one sub-folder per class, ``<mesh-dir>/<label>/<clip>.npz``
(the GVHMR export or ``rfsim.io_mesh.save_sequence``).
Output: ``<out>/<label>/<clip>__c<k>.npz`` (see ``rfsim.dataset``). Re-running skips files
that exist, so a stopped run can continue.

Usage:
    python scripts/simulate_dataset.py --mesh-dir PATH/meshes --imwut-dir PATH/IMWUT20_DataAndCodes \
        --out outputs/simset --copies 10 --workers 14
"""

import argparse
import time
from pathlib import Path

from rfsim.augment import AugmentSpec
from rfsim.body_parts import load_body_parts
from rfsim.config import SimConfig, mmfi_config, random_mmfi_config
from rfsim.dataset import simulate_clip
from rfsim.io_mesh import load_sequence


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh-dir", required=True)
    ap.add_argument("--imwut-dir", required=True, help="only for the SMPL body-part index files")
    ap.add_argument("--out", default="outputs/simset")
    ap.add_argument("--copies", type=int, default=10, help="augmented copies per clip (plus 1 unchanged)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=None, help="cut each clip (quick test)")
    ap.add_argument("--layout", choices=("paper", "mmfi"), default="paper",
                    help="paper: 3 links of Fig. 3, 200 Hz. mmfi: MM-Fi's 1 Tx / 3 Rx, 100 Hz, random Tx place")
    args = ap.parse_args()

    parts = load_body_parts(Path(args.imwut_dir) / "MeshInfoMatFiles")
    # all body parts, the same for every class
    cfg, sampler = (SimConfig(), None) if args.layout == "paper" else (mmfi_config(), random_mmfi_config)
    clips = sorted(Path(args.mesh_dir).glob("*/*.npz"))
    print(f"{len(clips)} clips, {args.copies + 1} copies each, {args.workers} workers", flush=True)
    t_start = time.time()
    for i, path in enumerate(clips, 1):
        seq = load_sequence(path)
        seq.label = path.parent.name
        if args.max_seconds:
            keep = seq.t <= args.max_seconds
            seq.t, seq.verts = seq.t[keep], seq.verts[keep]
        t0 = time.time()
        simulate_clip(seq, path.stem, parts, cfg, args.out, n_copies=args.copies, seed=args.seed,
                      spec=AugmentSpec(), workers=args.workers, cfg_sampler=sampler)
        print(f"[{i}/{len(clips)}] {seq.label}/{path.stem}: {seq.t[-1]:.1f} s clip, "
              f"{time.time() - t0:.0f} s (total {(time.time() - t_start) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
