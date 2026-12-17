"""Turn MM-Fi's real WiFi CSI into test samples (same file format as the simulated set).

Only the actions in ``rfsim.io_mmfi.CLASS_MAP`` are used. Output:
``<out>/<label>/<env>_<subject>_<action>__c0.npz``. Repetitions are found from the
WiFi alone (``rfsim.segment.rf_repetitions``).

Usage:
    python scripts/mmfi_real_spectrograms.py --mmfi-dir PATH/MMFi --out outputs/mmfi_real
"""

import argparse
from pathlib import Path

import numpy as np

from rfsim.io_mmfi import CLASS_MAP, CSI_FS, csi_spectrograms, iter_sequences, load_csi
from rfsim.segment import rf_repetitions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mmfi-dir", required=True)
    ap.add_argument("--out", default="outputs/mmfi_real")
    args = ap.parse_args()
    n = 0
    for env, subj, act, folder in iter_sequences(args.mmfi_dir, set(CLASS_MAP)):
        label = CLASS_MAP[act]
        path = Path(args.out) / label / f"{env}_{subj}_{act}__c0.npz"
        if path.exists():
            continue
        try:
            amp = load_csi(folder)
        except FileNotFoundError as e:
            print("skip:", e)
            continue
        sp, F, T = csi_spectrograms(amp)
        reps, period = rf_repetitions(sp, T, CSI_FS)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, sp=sp.astype(np.float32), F=F, T=T, fs=CSI_FS,
                            reps=np.asarray(reps, float).reshape(-1, 2), label=label,
                            clip=f"{env}_{subj}_{act}", copy=0, period_s=period, subject=subj, env=env)
        n += 1
        print(f"{env}/{subj}/{act} -> {label}: {len(reps)} repetitions, period {period:.2f} s", flush=True)
    print(f"wrote {n} files")


if __name__ == "__main__":
    main()
