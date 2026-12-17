"""Run GVHMR on videos and export SMPL meshes for rfsim (no rendering).

Run from the GVHMR repository root, with the GVHMR Python environment:

    python /path/to/rf-from-video/colab/run_gvhmr.py --videos VIDEO_DIR --out MESH_DIR --static-cam

VIDEO_DIR layout: VIDEO_DIR/<activity label>/<clip>.mp4
Output:           MESH_DIR/<activity label>/<clip>.npz with
                  verts (T, 6890, 3) float32 (float16 with --float16), y up (GVHMR world axes),
                  joints (T, 22, 3) SMPL-X body joints (same axes), fps, label, source.
"""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import hydra
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd() / "tools" / "demo"))
import demo  # noqa: E402  (GVHMR tools/demo/demo.py)
from hmr4d.utils.net_utils import detach_to_cpu, to_cuda  # noqa: E402
from hmr4d.utils.smplx_utils import make_smplx  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _reuse(cls):
    """Build a model once and reuse it for every clip. GVHMR's demo loads ViTPose-H and the
    HMR2 feature network again for each video, which costs time on every clip."""
    made = []

    def make(*args, **kwargs):
        if not made:
            made.append(cls(*args, **kwargs))
        return made[0]
    return make


demo.VitPoseExtractor = _reuse(demo.VitPoseExtractor)
demo.Extractor = _reuse(demo.Extractor)


def video_fps(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not fps or fps <= 0:
        raise RuntimeError(f"cannot read fps of {path}")
    return float(fps)


_MODEL = {}


def gvhmr_model(cfg):
    """Load the GVHMR network once and reuse it for every clip (saves GPU memory and time)."""
    if "net" not in _MODEL:
        model = hydra.utils.instantiate(cfg.model, _recursive_=False)
        model.load_pretrained_model(cfg.ckpt_path)
        _MODEL["net"] = model.eval().cuda()
    return _MODEL["net"]


def predict(video: Path, work_dir: Path, static_cam: bool) -> dict:
    sys.argv = ["demo.py", f"--video={video}", f"--output_root={work_dir}"] + (["-s"] if static_cam else [])
    cfg = demo.parse_args_to_cfg()
    demo.run_preprocess(cfg)
    data = demo.load_data_dict(cfg)
    res_path = Path(cfg.paths.hmr4d_results)
    if not res_path.exists():
        with torch.no_grad():
            pred = detach_to_cpu(gvhmr_model(cfg).predict(data, static_cam=cfg.static_cam))
        torch.save(pred, res_path)
    pred = torch.load(res_path)
    shutil.rmtree(cfg.output_dir, ignore_errors=True)   # per-clip temp files (video copy, features)
    torch.cuda.empty_cache()
    return pred


@torch.no_grad()
def smpl_vertices(pred: dict, smplx_model, smplx2smpl):
    """SMPL vertices (T, 6890, 3) and SMPL-X body joints (T, 22, 3), world axes."""
    out = smplx_model(**to_cuda(pred["smpl_params_global"]))
    verts = torch.stack([smplx2smpl @ v for v in out.vertices])     # SMPL-X -> SMPL (6890)
    return verts.cpu().numpy().astype(np.float32), out.joints[:, :22].cpu().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="outputs/rfsim_work")
    ap.add_argument("--static-cam", action="store_true", help="camera does not move (most gym videos)")
    ap.add_argument("--float16", action="store_true", help="store vertices as float16 (half the size, ~0.5 mm steps)")
    args = ap.parse_args()

    print("loading body model", flush=True)
    smplx_model = make_smplx("supermotion").cuda()
    smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt").cuda()
    videos = sorted(p for p in Path(args.videos).rglob("*") if p.suffix.lower() in VIDEO_EXT)
    print(f"{len(videos)} videos", flush=True)
    for i, v in enumerate(videos, 1):
        label = v.parent.name
        dst = Path(args.out) / label / f"{v.stem}.npz"
        if dst.exists():
            print(f"[{i}/{len(videos)}] skip {dst}", flush=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{i}/{len(videos)}] start {v.name}", flush=True)
        tic = time.time()
        pred = predict(v, Path(args.work) / label, args.static_cam)
        verts, joints = smpl_vertices(pred, smplx_model, smplx2smpl)
        if args.float16:
            verts = verts.astype(np.float16)
        tmp = dst.with_name(dst.stem + ".part.npz")   # write then rename: a cut-off run leaves no broken .npz
        np.savez_compressed(tmp, verts=verts, joints=joints, fps=video_fps(v), up_axis="y",
                            label=label, source=f"gvhmr:{v.name}")
        os.replace(tmp, dst)
        print(f"[{i}/{len(videos)}] done {label}/{v.name}: {len(verts)} frames, {time.time() - tic:.0f} s", flush=True)


if __name__ == "__main__":
    main()
