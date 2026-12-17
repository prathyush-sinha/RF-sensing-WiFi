# Activity classifiers

Two classifiers are trained on simulated WiFi only and tested on real WiFi.

## Baseline: the paper's method

- `rfsim/segment.py` cuts each recording into repetitions. Training clips use the mesh
  (rest pose = the extreme of the body-size signal where the body moves least).
  Real WiFi uses the rest periods (valleys) of the motion energy, as in the paper.
- `rfsim/features.py` gives the paper's 33 features per repetition.
- `rfsim/baseline.py` trains a linear softmax model with oversampling. A recording is
  classified by the mean probability of its repetitions.

## Deep model (new)

- `rfsim/deep.py`: a small 2-D CNN on 2 s windows of the 3 link spectrograms.
- No repetition cutting is needed.
- Input is the energy distribution over Doppler frequency in each time column (log),
  not the absolute power. Real and simulated power differ a lot; the distribution less so.
- Training adds a random noise floor, frequency and time masks, and time shifts.
- Trains on a CPU in minutes.

## Real test data: MM-Fi

- `rfsim/io_mmfi.py` reads MM-Fi's CSI amplitude (3 receive antennas, 114 subcarriers,
  100 samples/s) and makes one spectrogram per antenna (mean over subcarriers).
- Classes: 8 leg and whole-body actions, left and right merged
  (`CLASS_MAP`: mark time, front lunge, squat, side lunge, pick up, kick, jump up, bow).
- `rfsim/config.py: mmfi_config()` simulates MM-Fi's layout (1 Tx, 3 Rx antennas, 100 Hz,
  1-50 Hz Doppler). Only part of the layout is published, so training copies draw the
  unknown Tx direction and antenna heights at random (`random_mmfi_config`).

## Scripts

| Step | Script |
| --- | --- |
| Simulate a training set from mesh clips | `scripts/simulate_dataset.py --layout paper|mmfi` |
| Cross-validate on simulated data | `scripts/train_baseline.py`, `scripts/train_deep.py` |
| Extract only the needed MM-Fi files from its zips | `scripts/extract_mmfi.py` |
| MM-Fi RGB frames to one mp4 per recording (for GVHMR) | `scripts/mmfi_rgb_to_mp4.py` |
| Real MM-Fi WiFi to test samples | `scripts/mmfi_real_spectrograms.py` |
| Train on simulated, test on real | `scripts/eval_sim2real.py` |
| Test the repetition splitter against MM-Fi's marked repetitions | `scripts/eval_rep_splitter.py` |
| Low-band spectrograms (band-pass + PCA) for real or simulated WiFi | `scripts/make_lowband.py` |
| Subject / room splits (MM-Fi split, leave one room out), sim-to-real and real-to-real | `scripts/eval_splits.py` |
| The same on Modal GPUs, one container per fold | `cloud/train_modal.py` |
| Simulate the training set on Modal CPUs | `cloud/simulate_modal.py` |

Results on MM-Fi: `docs/mmfi_sim2real.md`.
