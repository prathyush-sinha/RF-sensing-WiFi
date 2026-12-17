# MM-Fi: sim-to-real and real-to-real

Simulated recordings: 1760. Real recordings: 440. Classes: bow, front_lunge, jump_up, kick, mark_time, pick_up, side_lunge, squat.
Chance is 0.125. Scores are per recording (accuracy / macro F1).

| fold | test rec | sim2real/baseline |
| --- | --- | --- |
| room_E01 | 110 | 0.182 / 0.065 |
| room_E02 | 110 | 0.155 / 0.056 |
| room_E03 | 110 | 0.109 / 0.040 |
| room_E04 | 110 | 0.200 / 0.069 |
| room mean | | 0.161 / 0.057 |

## room_E01

### sim2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 0 | 0 | 0 | 4 | 0 | 6 | 0 | 0 |
| front_lunge | 0 | 0 | 0 | 11 | 0 | 9 | 0 | 0 |
| jump_up | 0 | 0 | 0 | 7 | 0 | 3 | 0 | 0 |
| kick | 0 | 0 | 0 | 16 | 0 | 4 | 0 | 0 |
| mark_time | 0 | 0 | 0 | 9 | 0 | 1 | 0 | 0 |
| pick_up | 0 | 0 | 0 | 6 | 0 | 4 | 0 | 0 |
| side_lunge | 0 | 0 | 0 | 9 | 0 | 11 | 0 | 0 |
| squat | 0 | 0 | 0 | 6 | 0 | 4 | 0 | 0 |


## room_E02

### sim2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 0 | 0 | 0 | 4 | 0 | 6 | 0 | 0 |
| front_lunge | 0 | 0 | 0 | 16 | 0 | 4 | 0 | 0 |
| jump_up | 0 | 0 | 0 | 10 | 0 | 0 | 0 | 0 |
| kick | 0 | 0 | 0 | 13 | 0 | 7 | 0 | 0 |
| mark_time | 0 | 0 | 0 | 4 | 0 | 6 | 0 | 0 |
| pick_up | 0 | 0 | 0 | 6 | 0 | 4 | 0 | 0 |
| side_lunge | 0 | 0 | 0 | 13 | 0 | 7 | 0 | 0 |
| squat | 0 | 0 | 0 | 4 | 0 | 6 | 0 | 0 |


## room_E03

### sim2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 0 | 0 | 0 | 5 | 0 | 5 | 0 | 0 |
| front_lunge | 0 | 0 | 0 | 12 | 0 | 8 | 0 | 0 |
| jump_up | 0 | 0 | 0 | 5 | 0 | 5 | 0 | 0 |
| kick | 0 | 0 | 0 | 9 | 0 | 11 | 0 | 0 |
| mark_time | 0 | 0 | 0 | 5 | 0 | 5 | 0 | 0 |
| pick_up | 0 | 0 | 0 | 7 | 0 | 3 | 0 | 0 |
| side_lunge | 0 | 0 | 0 | 13 | 0 | 7 | 0 | 0 |
| squat | 0 | 0 | 0 | 8 | 0 | 2 | 0 | 0 |


## room_E04

### sim2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 0 | 0 | 0 | 9 | 0 | 1 | 0 | 0 |
| front_lunge | 0 | 0 | 0 | 14 | 0 | 6 | 0 | 0 |
| jump_up | 0 | 0 | 0 | 9 | 0 | 1 | 0 | 0 |
| kick | 0 | 0 | 0 | 19 | 0 | 1 | 0 | 0 |
| mark_time | 0 | 0 | 0 | 8 | 0 | 2 | 0 | 0 |
| pick_up | 0 | 0 | 0 | 7 | 0 | 3 | 0 | 0 |
| side_lunge | 0 | 0 | 0 | 16 | 0 | 4 | 0 | 0 |
| squat | 0 | 0 | 0 | 9 | 0 | 1 | 0 | 0 |
