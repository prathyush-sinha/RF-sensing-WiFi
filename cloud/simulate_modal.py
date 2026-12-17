"""Simulate the WiFi training set on Modal (modal.com) CPUs: one container per clip, many at once.

Same output as ``scripts/simulate_dataset.py``: ``<out>/<label>/<clip>__c<k>.npz``. The results are
identical (same code, same random seeds per clip). Clips whose copies already exist in ``--out``
are skipped, so this can finish a run that was started on the PC.

The meshes are uploaded once to a private Modal volume (``rfsim-sim``); clips already there are not
uploaded again. The simulated files come back as the calls finish and are written to ``--out``.

One-time setup (any Python 3.10+ with modal installed):
    pip install modal
    modal setup

Run (from the repository root):
    modal run cloud/simulate_modal.py --mesh-dir ../outputs/mmfi/meshes \
        --imwut-dir ../data/imwut20 --out ../outputs/mmfi/sim_v2 \
        --copies 1 --containers 50

Options:
    --limit N        only the first N clips still to do (a short test)
    --cpu N          physical cores per container (default 8)
"""

import io
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
VOL_NAME = "rfsim-sim"
VOL = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy==2.4.6", "scipy==1.17.1")
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_dir(str(ROOT / "rfsim"), "/root/rfsim", ignore=["__pycache__"])
)

app = modal.App("rfsim-sim", image=image)
volume = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


@app.function(cpu=8, memory=16384, volumes={VOL: volume}, timeout=3600, max_containers=50, retries=1)
def simulate_one(rel: str, copies: int, layout: str, seed: int, workers: int) -> dict:
    """Simulate one clip (``<label>/<clip>.npz`` in the volume). Returns {file name: npz bytes}."""
    import sys
    sys.path.insert(0, "/root")
    import tempfile

    from rfsim.augment import AugmentSpec
    from rfsim.body_parts import load_body_parts
    from rfsim.config import SimConfig, mmfi_config, random_mmfi_config
    from rfsim.dataset import simulate_clip
    from rfsim.io_mesh import load_sequence

    parts = load_body_parts(f"{VOL}/MeshInfoMatFiles")
    cfg, sampler = (SimConfig(), None) if layout == "paper" else (mmfi_config(), random_mmfi_config)
    path = Path(VOL) / "meshes" / rel
    seq = load_sequence(path)
    seq.label = path.parent.name
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        written = simulate_clip(seq, path.stem, parts, cfg, tmp, n_copies=copies, seed=seed,
                                spec=AugmentSpec(), workers=workers, cfg_sampler=sampler)
        out = {Path(p).relative_to(tmp).as_posix(): Path(p).read_bytes() for p in written}
    print(f"{rel}: {time.time() - t0:.0f} s", flush=True)
    return out


def _list(remote_dir):
    try:
        entries = volume.listdir(remote_dir, recursive=True)
    except (modal.exception.NotFoundError, FileNotFoundError):
        return set()
    prefix = remote_dir.strip("/") + "/"
    return {e.path.lstrip("/")[len(prefix):] for e in entries if e.type == modal.volume.FileEntryType.FILE}


@app.local_entrypoint()
def main(mesh_dir: str, imwut_dir: str, out: str, copies: int = 1, layout: str = "mmfi", seed: int = 0,
         containers: int = 50, cpu: float = 8, limit: int = 0):
    mesh_dir, out = Path(mesh_dir), Path(out)
    clips = sorted(p.relative_to(mesh_dir).as_posix() for p in mesh_dir.glob("*/*.npz"))

    def done(rel):
        stem = rel[:-4]
        return all((out / f"{stem}__c{k}.npz").exists() for k in range(copies + 1))

    todo = [c for c in clips if not done(c)]
    if limit:
        todo = todo[:limit]
    print(f"{len(clips)} clips, {len(clips) - len(todo) if not limit else 'some'} done, {len(todo)} to simulate")
    if not todo:
        return

    have = _list("meshes")
    parts_dir = Path(imwut_dir) / "MeshInfoMatFiles"
    with volume.batch_upload(force=True) as up:
        if not _list("MeshInfoMatFiles"):
            up.put_directory(str(parts_dir), "MeshInfoMatFiles")
        new = [c for c in todo if c not in have]
        print(f"uploading {len(new)} meshes", flush=True)
        for c in new:
            up.put_file(str(mesh_dir / c), f"meshes/{c}")

    fn = simulate_one.with_options(cpu=cpu, max_containers=containers)
    workers = max(2, int(2 * cpu) - 1)
    tic, n = time.time(), 0
    for res in fn.map(todo, kwargs={"copies": copies, "layout": layout, "seed": seed, "workers": workers},
                      order_outputs=False, return_exceptions=True):
        if isinstance(res, Exception):
            print("ERROR:", res, flush=True)
            continue
        for name, data in res.items():
            dst = out / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(dst)
        n += 1
        print(f"[{n}/{len(todo)}] {next(iter(res), '?')} ({(time.time() - tic) / 60:.1f} min)", flush=True)
    print(f"done: {n} of {len(todo)} clips in {(time.time() - tic) / 60:.1f} min")
