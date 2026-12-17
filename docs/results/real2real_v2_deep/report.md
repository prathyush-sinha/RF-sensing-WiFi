# MM-Fi: sim-to-real and real-to-real

Simulated recordings: 0. Real recordings: 440. Classes: bow, front_lunge, jump_up, kick, mark_time, pick_up, side_lunge, squat.
Chance is 0.125. Scores are per recording (accuracy / macro F1).

| fold | test rec | real2real/deep |
| --- | --- | --- |
| room_E01 | 110 | 0.282 / 0.302 |
| room_E02 | 110 | 0.273 / 0.260 |
| room_E03 | 110 | 0.318 / 0.297 |
| room_E04 | 110 | 0.164 / 0.145 |
| room mean | | 0.259 / 0.251 |

## room_E01

### real2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 5 | 2 | 0 | 1 | 0 | 0 | 1 | 1 |
| front_lunge | 1 | 5 | 1 | 3 | 2 | 3 | 1 | 4 |
| jump_up | 0 | 0 | 5 | 1 | 2 | 0 | 2 | 0 |
| kick | 1 | 2 | 0 | 8 | 0 | 3 | 5 | 1 |
| mark_time | 0 | 0 | 2 | 0 | 4 | 0 | 1 | 3 |
| pick_up | 0 | 2 | 0 | 5 | 0 | 1 | 1 | 1 |
| side_lunge | 2 | 3 | 0 | 8 | 0 | 4 | 1 | 2 |
| squat | 1 | 6 | 0 | 1 | 0 | 0 | 0 | 2 |


## room_E02

### real2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 6 | 1 | 0 | 0 | 1 | 0 | 2 | 0 |
| front_lunge | 4 | 6 | 0 | 4 | 0 | 2 | 2 | 2 |
| jump_up | 3 | 0 | 5 | 0 | 2 | 0 | 0 | 0 |
| kick | 5 | 2 | 0 | 6 | 1 | 1 | 5 | 0 |
| mark_time | 2 | 0 | 2 | 0 | 5 | 0 | 1 | 0 |
| pick_up | 1 | 2 | 0 | 1 | 1 | 0 | 3 | 2 |
| side_lunge | 0 | 1 | 3 | 13 | 2 | 0 | 1 | 0 |
| squat | 1 | 4 | 1 | 1 | 1 | 0 | 1 | 1 |


## room_E03

### real2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 1 | 5 | 0 | 1 | 2 | 0 | 1 | 0 |
| front_lunge | 3 | 12 | 0 | 1 | 1 | 1 | 1 | 1 |
| jump_up | 0 | 2 | 4 | 2 | 2 | 0 | 0 | 0 |
| kick | 0 | 5 | 1 | 3 | 1 | 0 | 8 | 2 |
| mark_time | 0 | 4 | 0 | 0 | 4 | 2 | 0 | 0 |
| pick_up | 1 | 6 | 0 | 0 | 0 | 2 | 1 | 0 |
| side_lunge | 1 | 3 | 0 | 6 | 0 | 2 | 8 | 0 |
| squat | 0 | 6 | 0 | 0 | 0 | 1 | 2 | 1 |


## room_E04

### real2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 4 | 1 | 0 | 2 | 0 | 0 | 3 | 0 |
| front_lunge | 5 | 1 | 1 | 5 | 0 | 4 | 0 | 4 |
| jump_up | 3 | 0 | 2 | 1 | 1 | 0 | 3 | 0 |
| kick | 6 | 0 | 3 | 3 | 0 | 5 | 3 | 0 |
| mark_time | 3 | 0 | 1 | 1 | 1 | 2 | 1 | 1 |
| pick_up | 3 | 1 | 0 | 1 | 0 | 1 | 4 | 0 |
| side_lunge | 6 | 0 | 2 | 4 | 0 | 2 | 6 | 0 |
| squat | 4 | 1 | 0 | 2 | 0 | 1 | 2 | 0 |
