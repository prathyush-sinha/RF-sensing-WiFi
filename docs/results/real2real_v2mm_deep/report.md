# MM-Fi: sim-to-real and real-to-real

Simulated recordings: 0. Real recordings: 440. Classes: bow, front_lunge, jump_up, kick, mark_time, pick_up, side_lunge, squat.
Chance is 0.125. Scores are per recording (accuracy / macro F1).

| fold | test rec | real2real/deep |
| --- | --- | --- |
| mmfi_S31-S40 | 110 | 0.227 / 0.198 |

## mmfi_S31-S40

### real2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 2 | 3 | 0 | 0 | 0 | 1 | 3 | 1 |
| front_lunge | 5 | 3 | 0 | 3 | 0 | 0 | 2 | 7 |
| jump_up | 3 | 3 | 2 | 0 | 1 | 0 | 1 | 0 |
| kick | 5 | 1 | 2 | 2 | 1 | 0 | 8 | 1 |
| mark_time | 2 | 1 | 1 | 1 | 3 | 1 | 1 | 0 |
| pick_up | 3 | 0 | 0 | 3 | 0 | 0 | 3 | 1 |
| side_lunge | 1 | 1 | 3 | 2 | 0 | 1 | 12 | 0 |
| squat | 2 | 2 | 0 | 1 | 0 | 0 | 4 | 1 |
