# rfsim: WiFi sensing signals from video body meshes

`rfsim` turns a 3D human body mesh sequence (for example, extracted from a video)
into the WiFi signal that a transmitter-receiver pair near the person would measure.
It then makes the spectrograms used to train WiFi activity classifiers.

This project **builds on** the method and sample data of:

> H. Cai, B. Korany, C. R. Karanam, Y. Mostofi.
> "Teaching RF to Sense without RF Training Measurements."
> *Proc. ACM IMWUT* 4(4), Article 120, 2020. https://doi.org/10.1145/3432224

The original MATLAB code and the sample data are owned by UCSB and are for academic
use only ([lab page](https://web.ece.ucsb.edu/mostofi-lab/imwut20-data.html)).
They are **not** included in this repository. This repository is a new Python
implementation, written from the paper and checked against the original outputs.

## Status

| Part | Status |
| --- | --- |
| Python port of the pipeline (alignment, Born simulation, spectrogram) | Done, validated against MATLAB |
| GPU / vectorized simulator | Planned |
| Modern mesh recovery from video (GVHMR) to replace Mask R-CNN + HMR | Planned |
| Deep classifier + paper baseline (33 quantile features) | Planned |
| Test on real WiFi data (MM-Fi) | Planned |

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

## Install

```bash
pip install -e .[dev]
pytest -q
```

## Run on the IMWUT 2020 sample videos

You need a local copy of the original release (folder `IMWUT20_DataAndCodes`).

```bash
python scripts/simulate_imwut_samples.py --imwut-dir PATH/IMWUT20_DataAndCodes --out outputs/spectrograms
python scripts/compare_with_matlab.py   --imwut-dir PATH/IMWUT20_DataAndCodes --py outputs/spectrograms --report outputs/validation
```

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

- Code in this repository: MIT (see `LICENSE`).
- IMWUT 2020 code and data: UCSB, academic use only. Not redistributed here.
- SMPL body model: its own non-commercial license. Download it yourself; never commit it.
