"""Turn a simulated set (with ``amp``) or MM-Fi real WiFi into low-band spectrograms (``rfsim.lowband``).

Output has the same file format as the other sets (``<out>/<label>/<clip>__c<k>.npz``), so
``eval_splits.py``, ``train_deep.py`` etc. work on it unchanged. Repetitions are copied from
the input set.

Usage:
    python scripts/make_lowband.py sim  --src PATH/simset_v2/data --out PATH/sim_lowband
    python scripts/make_lowband.py sim  --src PATH/simset_v2/data --out PATH/sim_lowband_noise --noise-from real_hf.npy
    python scripts/make_lowband.py real --mmfi-dir PATH/MMFi --src PATH/real_spectrograms --out PATH/real_lowband
"""

import argparse
import zlib
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from rfsim.lowband import lowband_spectrograms


def sim_job(path, src, out, noise=None):
    dst = out / path.relative_to(src)
    if dst.exists():
        return
    d = dict(np.load(path))
    fs = float(d["fs"])
    fracs, rng = None, None
    if noise is not None:                       # reproducible per file
        rng = np.random.default_rng([zlib.crc32(path.name.encode()), 7])
        fracs = rng.choice(noise, size=len(d["amp"]))
        d["noise_fracs"] = fracs
    sp, F, T = lowband_spectrograms(list(d["amp"]), fs, noise_fracs=fracs, rng=rng)
    d.update(sp=sp.astype(np.float32), F=F, T=T)
    d.pop("amp")
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **d)


def real_job(item, src, out):
    from rfsim.io_mmfi import CLASS_MAP, CSI_FS, load_csi
    env, subj, act, folder = item
    label, clip = CLASS_MAP[act], f"{env}_{subj}_{act}"
    dst = out / label / f"{clip}__c0.npz"
    if dst.exists():
        return
    amp = load_csi(folder)                                   # (T, antennas, subcarriers)
    sp, F, T = lowband_spectrograms([amp[:, a, :] for a in range(amp.shape[1])], CSI_FS)
    old = np.load(src / label / f"{clip}__c0.npz")           # for the repetitions found earlier
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, sp=sp.astype(np.float32), F=F, T=T, fs=CSI_FS, reps=old["reps"], label=label,
                        clip=clip, copy=0, period_s=old["period_s"], subject=subj, env=env)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("sim", "real"))
    ap.add_argument("--src", required=True, help="sim: set with amp; real: old real set (for repetitions)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mmfi-dir", help="real only: MM-Fi root")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--noise-from", help="sim only: .npy of real high-band noise shares to match (add_noise)")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    if args.kind == "sim":
        items, fn = sorted(src.glob("*/*__c*.npz")), partial(
            sim_job, src=src, out=out, noise=np.load(args.noise_from) if args.noise_from else None)
    else:
        from rfsim.io_mmfi import CLASS_MAP, iter_sequences
        items, fn = list(iter_sequences(args.mmfi_dir, set(CLASS_MAP))), partial(real_job, src=src, out=out)
    with Pool(args.workers) as p:
        for i, _ in enumerate(p.imap_unordered(fn, items), 1):
            if i % 200 == 0 or i == len(items):
                print(f"{i}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
