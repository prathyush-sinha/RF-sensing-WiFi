# MM-Fi: sim-to-real and real-to-real

Simulated recordings: 0. Real recordings: 440. Classes: bow, front_lunge, jump_up, kick, mark_time, pick_up, side_lunge, squat.
Chance is 0.125. Scores are per recording (accuracy / macro F1).

| fold | test rec | real2real/baseline |
| --- | --- | --- |
| subjects_S08-S09-S10-S18-S19-S20-S28-S29-S38-S39 | 110 | 0.273 / 0.221 |

## subjects_S08-S09-S10-S18-S19-S20-S28-S29-S38-S39

### real2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 5 | 4 | 0 | 0 | 0 | 0 | 1 | 0 |
| front_lunge | 5 | 6 | 0 | 1 | 1 | 0 | 5 | 2 |
| jump_up | 0 | 1 | 4 | 1 | 1 | 0 | 3 | 0 |
| kick | 4 | 1 | 2 | 0 | 3 | 1 | 9 | 0 |
| mark_time | 2 | 4 | 3 | 0 | 0 | 0 | 1 | 0 |
| pick_up | 2 | 1 | 0 | 0 | 1 | 2 | 2 | 2 |
| side_lunge | 1 | 1 | 1 | 1 | 2 | 0 | 13 | 1 |
| squat | 1 | 2 | 1 | 1 | 1 | 0 | 4 | 0 |
