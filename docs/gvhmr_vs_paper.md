# GVHMR meshes vs the paper's HMR meshes

## Question

Can a modern, world-grounded mesh method (GVHMR, 2024) plus the new general
alignment replace the paper's Mask R-CNN + HMR meshes and per-activity alignment rules?

## Method

- Input: the 6 sample videos of the original release (made into mp4 files from the frames).
- GVHMR (commit `07baa88`) on a Kaggle T4 GPU gives SMPL meshes in world axes (`kaggle/gvhmr_to_rfsim_kaggle.ipynb`).
- Each GVHMR sequence is cut to the same time window as the paper meshes.
- `rfsim.align_general.align_world` aligns the meshes. No per-activity rules.
- `rfsim` simulates the 3 links (x, y, z) with the same settings as the paper.
- The result is compared with the paper's MATLAB spectrograms (`sp_all`).

Metrics per link:

- **r**: Pearson correlation of the two spectrograms, point by point (log power).
- **cos**: cosine similarity of the 0.5-quantile curves over frequency (the paper's motion feature).
- **Period**: repetition period in frames, GVHMR / paper.

Script: `scripts/compare_gvhmr_vs_paper.py`. Runtime: 6 minutes on 14 CPU cores.

## Results

| Video | Frames | Period (GVHMR / paper) | r (x / y / z) | cos (x / y / z) |
| --- | --- | --- | --- | --- |
| lateral lunge 2 | 287 | 61.7 / 61.7 | 0.48 / 0.55 / 0.43 | 0.92 / 0.92 / 0.92 |
| lateral lunge 5 | 809 | 100.6 / 100.6 | 0.27 / 0.49 / 0.34 | 0.87 / 0.92 / 0.84 |
| sit up 3-4 | 245 | 140.0 / 144.0 | 0.37 / 0.16 / 0.55 | 0.89 / 0.72 / 0.87 |
| sit up 6 | 289 | 79.3 / 78.3 | 0.23 / 0.38 / 0.59 | 0.89 / 0.85 / 0.94 |
| stiff-leg deadlift 4 | 275 | 110.5 / 110.5 | 0.69 / 0.47 / 0.13 | 0.83 / 0.78 / 0.76 |
| stiff-leg deadlift 6 | 470 | 96.2 / 96.0 | 0.83 / 0.56 / 0.59 | 0.84 / 0.80 / 0.96 |

Mean quantile cosine: **0.86** (range 0.72 to 0.96).
For reference, the paper reports 0.88 between simulated and real WiFi features.

## Findings

1. The repetition period agrees within 1 frame for 5 of 6 videos. Sit up 3-4 is 4 frames off.
2. The motion features (quantile curves) agree well (mean cosine 0.86).
   This is close to the paper's sim-vs-real agreement.
3. The point-by-point match (r) is lower. This is expected: the mesh method,
   the body shape and the alignment are all different, so small phase and power
   differences appear in each time-frequency cell.
4. The weakest links are sit up 3-4 link y and deadlift 4 link z.
   Both are links where a small heading or height difference changes the
   specular path a lot.

## Conclusion

GVHMR + general alignment is a usable replacement for the paper's mesh step.
It removes the per-activity alignment rules, so new activities and new videos
can be added without hand tuning.

## Figures

Spectrograms (paper meshes vs GVHMR meshes) for each video are in
`docs/figures/gvhmr_vs_paper/`:

![lateral lunge v-2](figures/gvhmr_vs_paper/gvhmr_vs_paper_lateral_lunge_v-2.png)

![lateral lunge v-5](figures/gvhmr_vs_paper/gvhmr_vs_paper_lateral_lunge_v-5.png)

![sit up v-3-4](figures/gvhmr_vs_paper/gvhmr_vs_paper_sit_up_v-3-4.png)

![sit up v-6](figures/gvhmr_vs_paper/gvhmr_vs_paper_sit_up_v-6.png)

![stiff leg deadlift v-4](figures/gvhmr_vs_paper/gvhmr_vs_paper_stiff_leg_deadlift_v-4.png)

![stiff leg deadlift v-6](figures/gvhmr_vs_paper/gvhmr_vs_paper_stiff_leg_deadlift_v-6.png)
