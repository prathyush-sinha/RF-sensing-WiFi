# Video-to-WiFi activity sensing (rfsim)

[![tests](https://github.com/prathyush-sinha/RF-sensing-WiFi/actions/workflows/tests.yml/badge.svg)](https://github.com/prathyush-sinha/RF-sensing-WiFi/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

`rfsim` turns ordinary video into simulated WiFi sensing data: it recovers a 3D body mesh per
frame, simulates the WiFi signal a transmitter-receiver pair would measure, and makes the
spectrograms used to train activity classifiers. It is then tested on 440 real WiFi recordings.

## Results at a glance

Benchmark: [MM-Fi](https://github.com/ybhbingo/MMFi_dataset), 40 people, 4 rooms, 8 activities, 440 recordings.
Leave one room out (test rooms and people never seen in training). Chance is 12.5%.

| Train on, test on | Accuracy | Macro F1 |
| --- | --- | --- |
| Simulated, then simulated (unseen people) | 73% | 0.70 |
| Real, then real (unseen people, seen rooms) | 43% | 0.39 |
| Real, then real (unseen room), CNN | 30% | 0.28 |
| Real, then real (unseen room), paper baseline | 18% | 0.16 |
| Simulated, then real | 9 to 16% | 0.05 to 0.09 |

The simulator and the CNN work, but models trained on simulation do not yet transfer to real
WiFi. The cause is measured: real CSI has about 3x more high-frequency noise than the simulation,
and the room layout is unknown. Full write-up: [docs/mmfi_sim2real.md](docs/mmfi_sim2real.md).
Raw result files: [docs/results](docs/results).

![Simulated vs real WiFi, low band](docs/figures/mmfi/sim_vs_real_lowband.png)

## Built on

This project **builds on** the method and sample data of:

> H. Cai, B. Korany, C. R. Karanam, Y. Mostofi.
> "Teaching RF to Sense without RF Training Measurements."
> *Proc. ACM IMWUT* 4(4), Article 120, 2020. https://doi.org/10.1145/3432224

The original MATLAB code and the sample data are owned by UCSB and are for academic
use only ([lab page](https://web.ece.ucsb.edu/mostofi-lab/imwut20-data.html)).
They are **not** included in this repository. This repository is a new Python
implementation, written from the paper and checked against the original outputs.
Everything under "New in rfsim" below is new work.

## Status

| Part | Status |
| --- | --- |
| Python port of the pipeline (alignment, Born simulation, spectrogram) | Done, validated against MATLAB |
| General alignment for any activity (no per-activity rules) | Done, tested on the 6 sample videos |
| Data augmentation (position, heading, speed, body size, Tx/Rx error) | Done |
| Modern mesh recovery from video (GVHMR) to replace Mask R-CNN + HMR | Done (Kaggle T4). Mean feature cosine 0.86 vs paper meshes, see `docs/gvhmr_vs_paper.md` |
| Cloud scale-out on Modal (simulation on CPUs, training on GPUs) | Done: 440 clips in about 15 min (`cloud/`) |
| Deep classifier + paper baseline (33 quantile features) | Done (`rfsim/baseline.py`, `rfsim/deep.py`); DANN option |
| Test on real WiFi data (MM-Fi, 440 recordings, 8 classes) | Done. Real-to-real CNN: 30% in an unseen room, 43% for unseen people (chance 12.5%). Sim-to-real: at chance; diagnosed in `docs/mmfi_sim2real.md` |

## How the pipeline works

1. **Mesh input.** One SMPL mesh (6,890 points) per video frame.
2. **Alignment** (`rfsim/alignment.py`). Eigen-analysis of the torso gives the body's
   local axes in a reference frame (standing or lying). All frames are rotated into the
   global axes of the sensing setup. The repetition period comes from the
   autocorrelation of the person's bounding box.
3. **Resampling** (`rfsim/pipeline.py`). Cubic spline to 200 Hz, then an 80-sample
   moving mean.
4. **Visibility** (`rfsim/visibility.py`). Hidden Point Removal (Katz et al. 2007)
   keeps only points seen by both the Tx and the Rx. Arms are removed.
5. **Born approximation** (`rfsim/born.py`). Each visible point is an independent
   scatterer with a quasi-specular weight. The received signal is the direct path plus
   the sum over all points.
6. **Spectrogram** (`rfsim/spectrogram.py`). |r(t)|^2, remove the slow part
   (0.15 s moving mean), STFT with a 0.4 s Hamming window, 1 to 100 Hz.

Default setup (`rfsim/config.py`): 5.18 GHz, three links along x, y and z (Fig. 3 of the paper).

## New in rfsim (beyond the paper code)

- **General alignment** (`rfsim/align_general.py`). With world-grounded meshes (gravity
  known), one rule aligns every activity: heading from the left-right legs, floor at z = 0,
  pelvis above the origin. Repetition period from the mesh alone.
  See `docs/general_alignment.md`.
- **Any mesh source** (`rfsim/io_mesh.py`). A simple `.npz` format (time, SMPL vertices, z up).
- **GVHMR on Kaggle** (`kaggle/gvhmr_to_rfsim_kaggle.ipynb`, `colab/run_gvhmr.py`). Video to
  world-grounded SMPL meshes on a free T4 GPU. Checked against the paper's meshes:
  mean motion-feature cosine 0.86, periods within 1 frame for 5 of 6 videos.
  See `docs/gvhmr_vs_paper.md`.
- **Augmentation** (`rfsim/augment.py`). Shift, turn, speed, body size and Tx/Rx position errors.
- **Real WiFi benchmark on MM-Fi** (`rfsim/io_mmfi.py`, `scripts/eval_splits.py`). MM-Fi standard
  split and leave-one-room-out, sim-to-real and real-to-real, baseline and CNN.
  Results and the sim-to-real diagnosis: `docs/mmfi_sim2real.md`.
- **Low-band processing** (`rfsim/lowband.py`). Band-pass and PCA over subcarriers (as in CARM),
  the same steps for real CSI and simulated signals, optional real-like receiver noise.
- **Domain-adversarial CNN** (`rfsim/deep.py`, `X_target=`). Gradient-reversal domain head that
  uses unlabeled real WiFi.
- **Cloud runs on Modal** (`cloud/simulate_modal.py`, `cloud/train_modal.py`, `cloud/gvhmr_modal.py`).

## Repository layout

```
rfsim/      the Python package (alignment, Born simulation, spectrograms, MM-Fi loader,
            low-band processing, baseline and CNN classifiers)
scripts/    command-line steps (simulate, make real spectrograms, train, evaluate)
cloud/      the same steps on Modal (GVHMR on GPUs, simulation on CPUs, training on GPUs)
colab/      GVHMR (video to SMPL meshes) on Google Colab
kaggle/     GVHMR on Kaggle
docs/       write-ups, results and figures
tests/      unit tests (no data needed)
```

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/prathyush-sinha/RF-sensing-WiFi.git
cd RF-sensing-WiFi
pip install -e ".[dev,ml]"      # numpy, scipy, matplotlib, scikit-learn, torch, pytest
pytest -q                        # all tests run without any dataset
pip install -e ".[cloud]"        # optional: Modal, for the cloud/ scripts
```

## Data you need (not in this repository)

None of the datasets or body models may be redistributed, so download them yourself.
The commands below assume this layout next to the repository:

```
workspace/
  RF-sensing-WiFi/        this repository
  data/
    imwut20/              IMWUT 2020 release (IMWUT20_DataAndCodes), from the lab page above
    mmfi/raw/             MM-Fi E01..E04 (WiFi CSI and RGB frames)
    body_models/          SMPL_NEUTRAL.pkl and SMPLX_NEUTRAL.npz
  outputs/                everything the scripts write
```

| What | Where to get it | Used for |
| --- | --- | --- |
| IMWUT 2020 sample data and MATLAB code | [Mostofi lab page](https://web.ece.ucsb.edu/mostofi-lab/imwut20-data.html) | validation, room layout files (`MeshInfoMatFiles`) |
| MM-Fi dataset | [MM-Fi on GitHub](https://github.com/ybhbingo/MMFi_dataset) (request access there) | real WiFi CSI and the RGB videos |
| SMPL (neutral) and SMPL-X | [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de), [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) (free registration) | mesh recovery with [GVHMR](https://github.com/zju3dv/GVHMR) |

## Run on the IMWUT 2020 sample videos

```bash
python scripts/simulate_imwut_samples.py --imwut-dir ../data/imwut20 --out ../outputs/imwut20/spectrograms
python scripts/compare_with_matlab.py   --imwut-dir ../data/imwut20 --py ../outputs/imwut20/spectrograms --report ../outputs/imwut20/validation
```

## Reproduce the MM-Fi study

Each step writes to `../outputs/mmfi/`. Steps 2, 3 and 6 can run on a PC or on Modal.

```bash
# 1. MM-Fi: extract WiFi CSI and turn RGB frames into videos (8 activities)
python scripts/extract_mmfi.py   --zip ../data/mmfi/E01.zip ../data/mmfi/E02.zip ../data/mmfi/E03.zip ../data/mmfi/E04.zip --out ../data/mmfi/raw
python scripts/mmfi_rgb_to_mp4.py --zip ../data/mmfi/all_images.zip --out ../data/mmfi/videos

# 2. Videos to SMPL meshes with GVHMR (needs a GPU): Modal, or the Colab/Kaggle notebook
modal run cloud/gvhmr_modal.py --videos-zip VIDEOS.zip --body-models-zip BODY_MODELS.zip --part all --download-to ../outputs/mmfi/meshes

# 3. Meshes to simulated WiFi, 4 random layouts per clip
modal run cloud/simulate_modal.py --mesh-dir ../outputs/mmfi/meshes --imwut-dir ../data/imwut20 --out ../outputs/mmfi/sim_v2 --copies 3
#    (or on a PC: python scripts/simulate_dataset.py --mesh-dir ... --imwut-dir ... --out ... --layout mmfi)

# 4. Real WiFi to spectrograms
python scripts/mmfi_real_spectrograms.py --mmfi-dir ../data/mmfi/raw --out ../outputs/mmfi/real_spectrograms

# 5. Low-band processing, the same for real and simulated WiFi
python scripts/make_lowband.py real --mmfi-dir ../data/mmfi/raw --src ../outputs/mmfi/real_spectrograms --out ../outputs/mmfi/real_lowband
python scripts/make_lowband.py sim  --src ../outputs/mmfi/sim_v2 --out ../outputs/mmfi/sim_lowband

# 6. Train and test (leave one room out), then write the report
python scripts/eval_splits.py --sim ../outputs/mmfi/sim_lowband --real ../outputs/mmfi/real_lowband --out ../outputs/mmfi/results/lowband --protocol loro
python scripts/eval_splits.py --report ../outputs/mmfi/results/lowband
```

The SMPL download names the neutral model `basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl`:
rename it to `SMPL_NEUTRAL.pkl`. SMPL-X ships `SMPLX_NEUTRAL.npz` as is.
`MMFi_action_segments.csv` (used by `scripts/eval_rep_splitter.py`) comes with the MM-Fi release.

Zip formats for step 2: videos as `<activity>/<clip>.mp4`; body models as
`smpl/SMPL_NEUTRAL.pkl` and `smplx/SMPLX_NEUTRAL.npz`. Every script prints its options with `--help`.
Results and their meaning: `docs/mmfi_sim2real.md`; raw result files: `docs/results/`. Classifier details: `docs/classifier.md`.

## Validation against the original MATLAB code

See `docs/validation.md` for the full table and figures.

On the 6 sample videos (18 link spectrograms), 15 spectrograms match the MATLAB
output to machine precision (relative error about 1e-12). The other 3 (all on the
ceiling link z) differ by at most 1.1 %, most likely because of a small difference in 2-D
interpolation. The 0.5-quantile curves match with cosine similarity 1.000 for all 18.

![stiff-leg deadlift, MATLAB vs Python](docs/figures/stiff-leg_deadlift_v6.png)

## Differences from the original code

- The specular angle uses `arccos` with clipping to [-1, 1]. MATLAB `acosd` can return
  complex values for rounding errors above 1.
- The surface-normal sign flip of the MATLAB code is not needed: the mirror reflection
  `i - 2 (i.n) n` does not change when `n` changes sign.
- Frame times are read with a regular expression, so videos longer than 99 s work.

## Licenses

- Code in this repository: MIT (see `LICENSE`). It covers only this code, not the data or models below.
- IMWUT 2020 code and data: UCSB, academic use only. Not redistributed here.
- SMPL body model: its own non-commercial license. Download it yourself; never commit it.
