# MM-Fi: sim-to-real and real-to-real

Simulated recordings: 0. Real recordings: 440. Classes: bow, front_lunge, jump_up, kick, mark_time, pick_up, side_lunge, squat.
Chance is 0.125. Scores are per recording (accuracy / macro F1).

| fold | test rec | real2real/deep |
| --- | --- | --- |
| subjects_S08-S09-S10-S18-S19-S20-S28-S29-S38-S39 | 110 | 0.427 / 0.391 |

## subjects_S08-S09-S10-S18-S19-S20-S28-S29-S38-S39

### real2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 5 | 4 | 0 | 0 | 1 | 0 | 0 | 0 |
| front_lunge | 2 | 11 | 2 | 1 | 1 | 0 | 3 | 0 |
| jump_up | 0 | 2 | 5 | 2 | 0 | 0 | 1 | 0 |
| kick | 0 | 1 | 1 | 10 | 0 | 1 | 7 | 0 |
| mark_time | 2 | 3 | 2 | 1 | 2 | 0 | 0 | 0 |
| pick_up | 3 | 0 | 1 | 1 | 0 | 2 | 1 | 2 |
| side_lunge | 0 | 1 | 1 | 7 | 0 | 1 | 10 | 0 |
| squat | 0 | 2 | 0 | 2 | 2 | 1 | 1 | 2 |
