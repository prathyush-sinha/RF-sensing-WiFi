# Raw results behind `docs/mmfi_sim2real.md`

Each folder has `results.json` (the run's options, per-fold scores and confusion matrices) and,
for most runs, `report.md` (the same as tables). Make `report.md` again from a results file with
`python scripts/eval_splits.py --report docs/results/<run>`.

Chance is 12.5% (8 classes). "loro" = leave one room out; "mmfi" = MM-Fi's own split
(train S01–S30, test S31–S40, room E04).

| Folder | What it tests | Processing | Protocol |
| --- | --- | --- | --- |
| `lowband_main` | Main run: sim-to-real and real-to-real, baseline and CNN | low band | loro |
| `sim2sim` | CNN trained and tested on simulated WiFi (held-out people) | low band | loro |
| `sim2real_baseline` | Sim-to-real, paper baseline | original | loro |
| `real2real_baseline` | Real-to-real, paper baseline | original | mmfi, loro |
| `real2real_deep` | Real-to-real, CNN | original | mmfi, loro |
| `real2real_v2_deep` | Real-to-real, CNN on a PC (CPU) | low band | loro |
| `real2real_v2mm_deep` | Real-to-real, CNN, MM-Fi's per-frame min-max first | low band | mmfi |
| `real2real_baseline_inroom` | Unseen people in seen rooms, baseline | original | subjects |
| `real2real_deep_inroom` | Unseen people in seen rooms, CNN | original | subjects |

Paths inside the files point to the local layout in the main README (`outputs/mmfi/...`).
The data itself is not shared (MM-Fi license).
