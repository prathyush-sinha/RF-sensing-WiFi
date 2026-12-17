"""Run GVHMR on many videos in parallel on Modal (modal.com) GPUs and download the meshes.

Same output as the Colab/Kaggle notebooks: <out>/<activity>/<clip>.npz (see colab/run_gvhmr.py).
Each GPU container takes a share of the clips. Clips already in the Modal volume are skipped,
so you can run the command again after a stop.

One-time setup on your PC (in the rfsim conda env):
    pip install modal
    modal setup                      # signs you in to Modal in the browser

Run (from the repository root):
    modal run cloud/gvhmr_modal.py --videos-zip ../data/mmfi/videos_part2.zip \
        --body-models-zip ../data/body_models.zip \
        --part part2 --gpus 8 --download-to ../outputs/mmfi/meshes

Options:
    --gpu L4             GPU type (T4, L4, A10, ...).
    --download-only      only download meshes that are already in the volume.
    --limit N            process only the first N clips (for a short test).

Clips that already have a mesh in the volume or in --download-to are skipped.

The body-model files (SMPL, SMPL-X) go to a private Modal volume in your account. They are not
put into the container image and not shared.
"""

import io
import subprocess
import threading
import time
import zipfile
from pathlib import Path, PurePosixPath

import modal

GVHMR_COMMIT = "07baa88d928103957f43689edb19abf5a8fba2f5"
HF = "https://huggingface.co/camenduru/GVHMR/resolve/main"   # copy used by the official GVHMR demo
WEIGHTS = {
    "gvhmr/gvhmr_siga24_release.ckpt": "gvhmr/gvhmr_siga24_release.ckpt",
    "hmr2/epoch=10-step=25000.ckpt": "hmr2/epoch%3D10-step%3D25000.ckpt",
    "vitpose/vitpose-h-multi-coco.pth": "vitpose/vitpose-h-multi-coco.pth",
    "yolo/yolov8x.pt": "yolo/yolov8x.pt",
}
GV = "/root/GVHMR"
CK = f"{GV}/inputs/checkpoints"
VOL_NAME = "rfsim-gvhmr"
VOL = "/vol"
RUN_GVHMR = Path(__file__).resolve().parent.parent / "colab" / "run_gvhmr.py"

# Modal itself needs Python 3.11+, but GVHMR needs Python 3.10 (its PyTorch3D wheel).
# So the container runs Python 3.11, and GVHMR gets its own Python 3.10 environment (made with uv).
GPY = "/opt/gvhmr-env/bin/python"
PIP = f"uv pip install --python {GPY}"
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "curl", "build-essential", "libgl1", "libglib2.0-0", "ffmpeg")
    .pip_install("uv")
    .run_commands(
        f"git clone -q https://github.com/zju3dv/GVHMR {GV} && cd {GV} && git checkout -q {GVHMR_COMMIT}",
        "uv python install 3.10",
        "uv venv --python 3.10 /opt/gvhmr-env",
        # chumpy and cython_bbox are old packages: build them with Cython and NumPy already present
        f'{PIP} pip setuptools wheel "cython<3" "numpy==1.23.5"',
        f"{PIP} --no-build-isolation chumpy cython_bbox",
        f"cd {GV} && {PIP} -r requirements.txt && {PIP} -e .",
        f'{GPY} -c "import torch, pytorch3d; print(torch.__version__)"',
    )
    .run_commands(*[f'mkdir -p "$(dirname "{CK}/{dst}")" && curl -fsSL --retry 3 -o "{CK}/{dst}" "{HF}/{src}"'
                    for dst, src in WEIGHTS.items()])
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_file(str(RUN_GVHMR), "/root/run_gvhmr.py")
)

app = modal.App("rfsim-gvhmr", image=image)
volume = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


def _commit_every(seconds, stop):
    while not stop.wait(seconds):
        try:
            volume.commit()
        except Exception as e:   # a failed background commit must not stop the run
            print("commit failed:", e, flush=True)


@app.function(gpu="L4", volumes={VOL: volume}, timeout=6 * 3600, max_containers=16)
def run_shard(clips: list, part: str) -> int:
    """Run GVHMR on some clips (paths relative to videos/<part>) and save meshes to the volume."""
    import os
    os.makedirs(f"{CK}/body_models", exist_ok=True)
    for sub in ("smpl", "smplx"):
        dst = f"{CK}/body_models/{sub}"
        if not os.path.exists(dst):
            os.symlink(f"{VOL}/body_models/{sub}", dst)
    shard = Path("/tmp/shard")
    for c in clips:                      # a folder with only this shard's videos
        link = shard / c
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(f"{VOL}/videos/{part}/{c}")
    out = f"{VOL}/meshes/{part}"
    stop = threading.Event()
    threading.Thread(target=_commit_every, args=(120, stop), daemon=True).start()
    try:
        subprocess.run([GPY, "/root/run_gvhmr.py", "--videos", str(shard), "--out", out,
                        "--work", "/tmp/rfsim_work", "--static-cam", "--float16"], cwd=GV, check=True)
    finally:
        stop.set()
        volume.commit()
    return len(clips)


def _upload_zip(zip_path, remote_dir, have):
    """Upload the members of a zip to the volume, except files already there."""
    z = zipfile.ZipFile(zip_path)
    todo = [m for m in z.namelist() if not m.endswith("/") and m not in have]
    if todo:
        print(f"upload {len(todo)} files from {Path(zip_path).name} -> {remote_dir}/")
        with volume.batch_upload(force=True) as up:
            for m in todo:
                up.put_file(io.BytesIO(z.read(m)), f"{remote_dir}/{m}")
    return [m for m in z.namelist() if not m.endswith("/")]


def _list(remote_dir):
    """Files under remote_dir in the volume, as paths relative to remote_dir."""
    try:
        entries = volume.listdir(remote_dir, recursive=True)
    except (modal.exception.NotFoundError, FileNotFoundError):   # folder does not exist yet
        return set()
    prefix = remote_dir.strip("/") + "/"
    out = set()
    for e in entries:
        if e.type != modal.volume.FileEntryType.FILE:
            continue
        p = e.path.lstrip("/")
        out.add(p[len(prefix):] if p.startswith(prefix) else p)
    return out


def _download(part, local_dir):
    remote = f"meshes/{part}"
    names = sorted(n for n in _list(remote) if n.endswith(".npz") and not n.endswith(".part.npz"))
    n_new = 0
    for n in names:
        dst = Path(local_dir) / n
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        with open(tmp, "wb") as f:
            for chunk in volume.read_file(f"{remote}/{n}"):
                f.write(chunk)
        tmp.replace(dst)
        n_new += 1
    print(f"{len(names)} meshes in the volume, {n_new} new downloaded to {local_dir}")


@app.local_entrypoint()
def main(part: str, videos_zip: str = "", body_models_zip: str = "", gpus: int = 8, gpu: str = "L4",
         download_to: str = "", download_only: bool = False, limit: int = 0):
    if not download_only:
        _upload_zip(body_models_zip, "body_models", _list("body_models"))
        clips = sorted(c for c in _upload_zip(videos_zip, f"videos/{part}", _list(f"videos/{part}"))
                       if c.lower().endswith(".mp4"))
        done = {n[:-4] for n in _list(f"meshes/{part}") if n.endswith(".npz") and not n.endswith(".part.npz")}
        if download_to and Path(download_to).is_dir():   # meshes you already have on your PC (e.g. from Colab)
            local = {p.relative_to(download_to).with_suffix("").as_posix() for p in Path(download_to).glob("*/*.npz")
                     if not p.name.endswith(".part.npz")}
            print(f"{len(local)} meshes already in {download_to}: skipped")
            done |= local
        todo = [c for c in clips if c.rsplit(".", 1)[0] not in done]
        if limit:
            todo = todo[:limit]
        print(f"{len(clips)} clips, {len(clips) - len(todo)} already done, {len(todo)} to run on {gpus} x {gpu}")
        if todo:
            n = min(gpus, len(todo))
            shards = [todo[i::n] for i in range(n)]
            tic = time.time()
            fn = run_shard.with_options(gpu=gpu)
            for k in fn.map(shards, kwargs={"part": part}, return_exceptions=True):
                print("shard finished:", k if not isinstance(k, Exception) else f"ERROR {k}", flush=True)
            print(f"GPU part took {(time.time() - tic) / 60:.1f} min")
    if download_to:
        _download(part, download_to)
