# General alignment: one rule for all activities

The paper aligns each activity with its own hand-written rule (standing frame,
lying frame, foot anchors, leg tilt). This is needed because HMR gives each frame
in camera axes, with no gravity direction.

World-grounded mesh models such as GVHMR already give the up direction.
`rfsim.align_general.align_world` then uses one rule for every activity:

1. **Heading.** Left leg minus right leg (thigh and foot centroids), projected on the
   floor and summed over time, is turned to +y. Standing people then face +x (link 1),
   as in Fig. 3 of the paper.
2. **Floor.** The 5th percentile of the per-frame lowest point is put at z = 0.
3. **Position.** The time-average of the pelvis is put above the origin.

It is one rigid transform per sequence, so real body motion (steps, jumps) stays.
The repetition period is also found from the mesh alone
(`body_extent_signal` + autocorrelation), without the Mask R-CNN box.

## Test on the IMWUT sample videos

For each video, the paper-aligned mesh is the reference. It is turned by a random
heading and moved by up to 3 m, then `align_world` aligns it again and WiFi is
simulated. The spectrograms are compared with the paper pipeline's spectrograms.

| Activity | Video | Heading added (deg) | Heading difference vs. paper rule (deg) | Period, paper box method (frames) | Period, mesh only (frames) | Pearson r of spectrograms (x / y / z) | Cosine sim. of 0.5-quantile curves (x / y / z) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lateral lunge | 2 | 49 | 2.0 | 61.7 | 62.0 | 0.58 / 0.62 / 0.72 | 0.93 / 0.95 / 0.97 |
| lateral lunge | 5 | 113 | 2.1 | 100.6 | 100.7 | 0.77 / 0.74 / 0.81 | 0.94 / 0.95 / 0.99 |
| sit up | 3-4 | 16 | -2.8 | 140.0 | 143.0 | 0.72 / 0.76 / 0.97 | 0.85 / 0.94 / 0.95 |
| sit up | 6 | 129 | 19.4 | 79.3 | 79.0 | 0.47 / 0.46 / 0.89 | 0.93 / 0.86 / 0.99 |
| stiff-leg deadlift | 4 | 131 | 2.3 | 110.5 | 110.5 | 0.84 / 0.67 / 0.72 | 0.92 / 0.85 / 0.87 |
| stiff-leg deadlift | 6 | -170 | -5.4 | 96.2 | 96.0 | 0.85 / 0.92 / 0.80 | 0.90 / 0.94 / 0.99 |

**What this shows**

- The result does not depend on the heading or position of the input. Any added turn
  (up to 170 degrees) is fully removed.
- The heading agrees with the paper's rules within 6 degrees for 5 of 6 videos.
  For sit-up video 6 the two rules differ by 19 degrees. It is not yet known which one
  is closer to the true heading.
- The mesh-only period agrees with the paper's box-based period within 3 frames
  for all 6 videos.
- The motion features match well: mean cosine similarity of the 0.5-quantile curves is
  0.93 (range 0.85 to 0.99). For comparison, the paper reports 0.88 between simulated
  and real WiFi (Sec. 4.4.1).
- The full spectrograms match less (mean Pearson r 0.74). The paper rules re-anchor the
  feet or hips in every frame. The general rule keeps one transform, so the person sits
  at a slightly different place. The interference pattern changes with position, but the
  speed content (what the classifier uses) stays. This is also why position augmentation
  (`rfsim/augment.py`) is important.

Reproduce:

```bash
python scripts/test_general_alignment.py --imwut-dir PATH/IMWUT20_DataAndCodes --ref outputs/spectrograms
```
