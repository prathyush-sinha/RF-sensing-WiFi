"""Run the split evaluation (``scripts/eval_splits.py``) on Modal: one container per fold, source and model.

The simulated and real sets are uploaded once to a private Modal volume (``rfsim-train``) under
``data/<folder name>``; files already there are skipped. Results come back as ``results.json``
and ``report.md`` in ``--out`` (same format as ``eval_splits.py``).

Run (from the repository root):
    modal run cloud/train_modal.py --sim ../outputs/mmfi/sim_lowband --real ../outputs/mmfi/real_lowband \
        --out ../outputs/mmfi/results/lowband --protocol loro --gpu L4

Options:
    --gpu none           CPU only (8 cores per container)
    --sources            sim2real,real2real (comma separated)
    --models             baseline,deep
    --max-copy N         use simulated copies 0..N only
"""

import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
VOL_NAME = "rfsim-train"
VOL = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy==2.4.6", "scipy==1.17.1", "scikit-learn==1.9.1", "torch==2.15.0")
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_dir(str(ROOT / "rfsim"), "/root/rfsim", ignore=["__pycache__"])
    .add_local_dir(str(ROOT / "scripts"), "/root/scripts", ignore=["__pycache__"])
)
app = modal.App("rfsim-train", image=image)
volume = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
_cache = {}
ROOMS = {f"E0{e}": [f"S{s:02d}" for s in range(10 * e - 9, 10 * e + 1)] for e in range(1, 5)}


def folds_for(protocol, test_subjects=None):
    """Same folds as scripts/eval_splits.py (kept here so the local side needs no numpy/torch)."""
    if protocol == "mmfi":
        return {"mmfi_S31-S40": ROOMS["E04"]}
    if protocol == "loro":
        return {f"room_{e}": subj for e, subj in ROOMS.items()}
    if protocol == "subjects":
        return {"subjects_" + "-".join(sorted(test_subjects)): list(test_subjects)}
    raise ValueError(protocol)


@app.function(cpu=8, memory=32768, volumes={VOL: volume}, timeout=4 * 3600, max_containers=40, retries=1)
def run_one(sim_name: str, real_name: str, test_subj: list, source: str, model: str, epochs: int, seed: int,
            max_copy: int) -> dict:
    import sys
    sys.path[:0] = ["/root", "/root/scripts"]
    import numpy as np
    import torch
    from eval_splits import run_job
    from rfsim.dataset import load_samples

    key = (sim_name, real_name, max_copy)
    if key not in _cache:
        sim = load_samples(f"{VOL}/data/{sim_name}") if sim_name else []
        if max_copy >= 0:
            sim = [s for s in sim if s.copy <= max_copy]
        real = load_samples(f"{VOL}/data/{real_name}")
        _cache[key] = (sim, real)
    sim, real = _cache[key]
    classes = np.unique([s.label for s in (sim or real)])
    real = [s for s in real if s.label in set(classes)]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    r = run_job(sim, real, classes, set(test_subj), source, model, epochs, seed, device)
    r["device"] = device
    r["classes"] = classes.tolist()
    return r


def _upload(local: Path, name: str):
    have = set()
    try:
        prefix = f"data/{name}/"
        have = {e.path.lstrip("/")[len(prefix):] for e in volume.listdir(f"data/{name}", recursive=True)
                if e.type == modal.volume.FileEntryType.FILE}
    except (modal.exception.NotFoundError, FileNotFoundError):
        pass
    files = sorted(p.relative_to(local).as_posix() for p in local.glob("*/*.npz"))
    new = [f for f in files if f not in have]
    print(f"{name}: {len(files)} files, uploading {len(new)}", flush=True)
    if new:
        with volume.batch_upload(force=True) as up:
            for f in new:
                up.put_file(str(local / f), f"data/{name}/{f}")
    return len(files)


@app.local_entrypoint()
def main(real: str, out: str, sim: str = "", protocol: str = "loro", test_subjects: str = "", gpu: str = "L4",
         sources: str = "sim2real,real2real", models: str = "baseline,deep", epochs: int = 30, seed: int = 0,
         max_copy: int = -1):
    sim_name = Path(sim).name if sim else ""
    real_name = Path(real).name
    n_sim = _upload(Path(sim), sim_name) if sim else 0
    n_real = _upload(Path(real), real_name)
    folds = {}
    for p in protocol.split(","):
        folds.update(folds_for(p, test_subjects.split(",") if test_subjects else None))
    srcs = [s for s in sources.split(",") if s != "sim2real" or sim]
    jobs = [(f, s, m) for f in folds for s in srcs for m in models.split(",")]
    print(f"{len(jobs)} jobs on {gpu or 'CPU'}", flush=True)
    gpu = "" if gpu.lower() in ("", "none", "cpu") else gpu
    fn = run_one.with_options(gpu=gpu or None)
    args = [(sim_name, real_name, sorted(folds[f]), s, m, epochs, seed, max_copy) for f, s, m in jobs]
    results = {"n_sim": n_sim, "n_real": n_real, "folds": {f: {"test_subjects": sorted(t)} for f, t in folds.items()},
               "args": {"sim": sim, "real": real, "protocol": protocol, "gpu": gpu, "epochs": epochs, "seed": seed,
                        "max_copy": max_copy}}
    tic = time.time()
    for (f, s, m), r in zip(jobs, fn.starmap(args, return_exceptions=True)):
        if isinstance(r, Exception):
            print(f"{f} {s}/{m}: ERROR {r}", flush=True)
            continue
        results["folds"][f][f"{s}/{m}"] = r
        results["folds"][f]["n_test"] = r["n_rec"]
        results["classes"] = r["classes"]
        print(f"{f} {s}/{m}: recording acc {r['rec_acc']:.3f}, macro F1 {r['rec_f1']:.3f} "
              f"({r['seconds']:.0f} s on {r['device']}, {(time.time() - tic) / 60:.1f} min)", flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "results.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {out}/results.json; make the report with: python scripts/eval_splits.py --report {out}")
