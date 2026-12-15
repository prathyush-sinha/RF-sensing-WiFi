# Validation against the original MATLAB code

The Python pipeline was run on the 6 sample videos of the IMWUT 2020 release
(3 activities x 2 videos, 3 links each). Its spectrograms were compared with the
spectrograms that the original MATLAB script saved in `simulated_spectrograms/`.

**Result:** 15 of 18 link spectrograms match to machine precision (relative error
about 1e-12). The other 3 are all link z (the ceiling link). They differ by at most
1.1 %, most likely because link z adds extra head points with 2-D linear interpolation, and the
Delaunay triangulation of SciPy and MATLAB can differ for near-degenerate points.
The 0.5-quantile curves (the paper's main feature) match with cosine similarity 1.000
for all 18.

Repetition start times also match for 5 of 6 videos. For sit-up video 6, the
saved MATLAB times are 4 frames (0.17 s) earlier than the Python times. The spectrograms
of that video still match, so the alignment is the same. The cause is not known yet.

Metrics:
- **Pearson r:** correlation of all spectrogram values.
- **Rel. error:** ||S_matlab - S_python|| / ||S_matlab||.
- **Cosine sim.:** of the 0.5-quantile curves (Eq. 6 of the paper), as in Sec. 4.4.1.

| Activity | Video | Link | Pearson r | Rel. error | Cosine sim. of 0.5-quantile curves |
| --- | --- | --- | --- | --- | --- |
| lateral lunge | 2 | x | 1.000 | 1.1e-12 | 1.000 |
| lateral lunge | 2 | y | 1.000 | 4.3e-13 | 1.000 |
| lateral lunge | 2 | z | 1.000 | 3.6e-12 | 1.000 |
| lateral lunge | 5 | x | 1.000 | 2.4e-12 | 1.000 |
| lateral lunge | 5 | y | 1.000 | 2.0e-12 | 1.000 |
| lateral lunge | 5 | z | 1.000 | 7.7e-12 | 1.000 |
| sit up | 3-4 | x | 1.000 | 6.3e-13 | 1.000 |
| sit up | 3-4 | y | 1.000 | 3.7e-13 | 1.000 |
| sit up | 3-4 | z | 1.000 | 2.2e-12 | 1.000 |
| sit up | 6 | x | 1.000 | 2.0e-12 | 1.000 |
| sit up | 6 | y | 1.000 | 4.8e-13 | 1.000 |
| sit up | 6 | z | 1.000 | 2.1e-03 | 1.000 |
| stiff-leg deadlift | 4 | x | 1.000 | 1.1e-12 | 1.000 |
| stiff-leg deadlift | 4 | y | 1.000 | 5.8e-13 | 1.000 |
| stiff-leg deadlift | 4 | z | 1.000 | 1.7e-05 | 1.000 |
| stiff-leg deadlift | 6 | x | 1.000 | 2.1e-12 | 1.000 |
| stiff-leg deadlift | 6 | y | 1.000 | 1.1e-12 | 1.000 |
| stiff-leg deadlift | 6 | z | 1.000 | 1.1e-02 | 1.000 |

## Figures

Each figure shows MATLAB (left) and Python (right) for links x, y and z.

![lateral lunge 2](figures/lateral_lunge_v2.png)
![lateral lunge 5](figures/lateral_lunge_v5.png)
![sit up 3-4](figures/sit_up_v3-4.png)
![sit up 6](figures/sit_up_v6.png)
![stiff-leg deadlift 4](figures/stiff-leg_deadlift_v4.png)
![stiff-leg deadlift 6](figures/stiff-leg_deadlift_v6.png)

## Run time

CPU only, 4 worker processes, about 15 ms per time sample per link
(200 samples per second of video). The 6 videos (about 84 s of video) take about 8 minutes.
