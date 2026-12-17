# Sim-to-real on MM-Fi: WiFi activity recognition trained on video-simulated WiFi

**Question.** Can a classifier trained only on WiFi signals *simulated from video* recognise
the same activities in *real* WiFi recordings?

**Short answer.** Not on MM-Fi, with this simulator. Sim-to-real stays at chance (12.5%) in
every version we tried, while a classifier trained on real WiFi reaches about 30% in an unseen
room and 43% for unseen people in a seen room, and a classifier trained and tested on
simulated WiFi reaches 73% for unseen people. This document explains the setup, the results,
and why the gap stays open. The pipeline, the real-to-real benchmark and the diagnosis are
the contributions.

## 1. Data

**MM-Fi** (Yang et al., NeurIPS 2023 Datasets and Benchmarks; licence CC BY-NC 4.0, not
redistributed here). 40 people in 4 rooms (E01: S01-S10, ..., E04: S31-S40), 27 actions,
about 30 s each, synchronised RGB and WiFi CSI.

- **Classes.** 8 leg and whole-body actions, left and right merged (`rfsim.io_mmfi.CLASS_MAP`):
  mark time, front lunge, side lunge, squat, pick up, kick, jump up, bow. 11 MM-Fi actions,
  so 440 recordings (40 people x 11), 110 per room.
- **Real WiFi.** One TP-Link N750 transmitter, 3 receive antennas, 114 subcarriers, 5 GHz.
  The router records up to 1000 Hz, but its firmware averages this to about 100 Hz
  (MM-Fi paper, Sec. 3.1). Only amplitude and phase are released; MM-Fi publishes no
  cleaned WiFi set (its loader only fills `inf` values and scales each 0.1 s frame to [0, 1]).

## 2. Pipeline

1. **Video to 3D body meshes.** MM-Fi RGB frames to one mp4 per recording, then GVHMR
   (world-grounded SMPL) on cloud GPUs (Colab and Modal). All 440 meshes checked against
   MM-Fi's 3D keypoints: 79 mm mean joint error per frame (63 mm bow to 95 mm mark time),
   the same in all 4 rooms, left/right swapped in 7 clips.
2. **Meshes to simulated WiFi** (`scripts/simulate_dataset.py --layout mmfi`, or
   `cloud/simulate_modal.py`). Born approximation as in Cai et al. (IMWUT 2020), with MM-Fi's
   layout: 1 Tx, 3 Rx antennas, 100 Hz. The Tx direction and the antenna heights are not
   published, so each augmented copy draws them at random (`random_mmfi_config`), plus
   position, heading, speed and body-size changes. 4 copies per clip, 1,760 recordings.
   On Modal, 440 clips take about 15 minutes on 50 CPU containers (the PC needs about 2
   minutes per clip); the output matches the PC run to 1e-10.
3. **Classifiers.**
   - *Baseline*: the paper's 33 quantile features per repetition, linear softmax.
   - *CNN*: small 2-D CNN on 2 s windows of the 3 antenna spectrograms; input is each time
     column's energy distribution (log), with noise, frequency/time masks and shifts.
     A recording is classified by the mean of its window probabilities.
4. **Evaluation** (`scripts/eval_splits.py`, or `cloud/train_modal.py` on GPUs). Scores are
   per recording, accuracy and macro F1. Splits:
   - **MM-Fi standard split**: train S01-S30, test S31-S40 (= unseen people in unseen room E04).
   - **Leave one room out**: 4 folds; each test room also has only unseen people.
   - For sim-to-real, the simulated clips of the test people are never used for training.

## 3. Results

Chance is 12.5% (8 classes). "Room mean" is the mean of the 4 leave-one-room-out folds.
Room E04 is the MM-Fi standard split.

### 3.1 Real-to-real (upper bound)

| Training data -> test | Processing | E01 | E02 | E03 | E04 | Room mean (acc / F1) |
| --- | --- | --- | --- | --- | --- | --- |
| Real, baseline | original | 19% | 22% | 14% | 16% | 18% / 0.15 |
| Real, CNN | original | 44% | 37% | 26% | 18% | 31% / 0.26 |
| Real, CNN | low band (Sec. 4) | 32% | 32% | 33% | 22% | 30% / 0.28 |

Unseen people in rooms the model has seen (2-3 test people per room), CNN, original
processing: **43%** (macro F1 0.39). So a new room costs about 12 points.

### 3.2 Sim-to-real

| Training data -> test | Processing | E01 | E02 | E03 | E04 | Room mean (acc / F1) |
| --- | --- | --- | --- | --- | --- | --- |
| Simulated, baseline | original | 18% | 16% | 11% | 20% | 16% / 0.06 |
| Simulated, baseline | low band | 12% | 14% | 12% | 10% | 12% / 0.09 |
| Simulated, CNN | low band | 16% | 13% | 14% | 9% | 13% / 0.05 |

A macro F1 near 0.05 means the model predicts almost one class for everything: "kick" for
the original baseline, "mark time" for the low-band CNN. Rescaling the real features with
real-data statistics (no labels) moved the original baseline's F1 only to 0.08-0.15.

### 3.3 Sim-to-sim (is the simulated task learnable?)

Train the CNN on the simulated WiFi of the training people, test on the unchanged simulation
(copy 0) of the held-out people. Low-band processing, leave one room out.

| Training data -> test | E01 | E02 | E03 | E04 | Room mean (acc / F1) |
| --- | --- | --- | --- | --- | --- |
| Simulated, CNN -> simulated | 73% | 68% | 79% | 70% | **73% / 0.70** |

The simulated classes are clearly separable for new people (most errors: pick up vs bow,
squat vs bow). So the simulator and the classifier work; sim-to-real fails because of the
gap between simulated and real WiFi, not because the simulated task is unlearnable.

## 4. Why sim-to-real fails here

![Simulated vs real spectrograms, original processing](figures/mmfi/sim_vs_real_spectrograms.png)

**The original spectrogram of real MM-Fi WiFi is mostly noise.** The paper's processing
(signal power, 0.15 s moving-mean removal, 0.4 s STFT, Doppler 1-50 Hz) keeps the fast
Doppler part. In MM-Fi that part is noise, so the repetitions are not visible, while the
simulated spectrograms show a clear peak below 10 Hz.

![Real CSI: raw amplitude, band-passed PCA component, antenna phase difference](figures/mmfi/csi_time_series.png)

**The movement is in the slow part of the real signal.** After a 0.3-20 Hz band-pass and PCA
over the 114 subcarriers (as in CARM), every squat or kick is clearly visible (middle column).
The same holds for the phase difference between two antennas (right column). This is
consistent with the router's averaging to 100 Hz, which removes most fast Doppler detail.

**Low-band processing** (`rfsim/lowband.py`): band-pass 0.3-20 Hz, first PCA component per
antenna, 1 s spectrogram from 0.5 to 20 Hz. The same steps are applied to the simulated
|r(t)| of each link (one stream, so no PCA). With it, the average simulated and real spectra
match closely:

![Simulated vs real, low band](figures/mmfi/sim_vs_real_lowband.png)

Yet sim-to-real stays at chance. The remaining differences we measured or know of:

1. **Noise.** Simulated signals have no receiver noise. In real WiFi the share of the
   low-band variance above 12 Hz has a median of 0.064; in the simulation, 0.019 (3x lower).
   The CNN reads the real noise as fast movement and predicts "mark time".
   `make_lowband.py --noise-from` adds matched noise; that run was stopped before results.
2. **Unknown layout.** The Tx position and antenna heights are drawn at random. The real
   multipath (walls, furniture) is not simulated at all.
3. **Low ceiling.** Even real-to-real reaches only about 30% in a new room, so any
   sim-to-real model is bounded well below the IMWUT paper's numbers, which used a
   different, high-rate WiFi setup.
4. **Run-to-run spread.** The same real-to-real setup varied by about 5 points between a CPU
   and a GPU run, as large as the differences between processing methods.

## 5. What would be needed next

- A WiFi dataset with a high CSI rate (no firmware averaging) and a published layout, so
  the Doppler signature that the simulator models is actually present in the real data.
- Receiver noise and static multipath in the simulator.
- Domain adaptation with unlabeled real WiFi: domain-adversarial training (DANN) is
  implemented (`--models dann` / `dann_t` in `scripts/eval_splits.py`) but not run.

## Reproduce

```bash
# simulated set (Modal; or scripts/simulate_dataset.py on a PC)
modal run cloud/simulate_modal.py --mesh-dir MESHES --imwut-dir IMWUT20_DataAndCodes --out SIM --copies 3
# real WiFi, original and low-band processing
python scripts/mmfi_real_spectrograms.py --mmfi-dir MMFI --out REAL
python scripts/make_lowband.py real --mmfi-dir MMFI --src REAL --out REAL_LOW
python scripts/make_lowband.py sim  --src SIM --out SIM_LOW
# train and test (PC), or on Modal GPUs
python scripts/eval_splits.py --sim SIM_LOW --real REAL_LOW --out RESULTS --protocol loro
modal run cloud/train_modal.py --sim SIM_LOW --real REAL_LOW --out RESULTS --protocol loro --gpu L4
python scripts/eval_splits.py --report RESULTS
```

Raw result files for every table: [`docs/results/`](results/README.md).
