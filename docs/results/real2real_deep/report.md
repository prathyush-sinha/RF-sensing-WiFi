# MM-Fi: sim-to-real and real-to-real

Simulated recordings: 0. Real recordings: 440. Classes: bow, front_lunge, jump_up, kick, mark_time, pick_up, side_lunge, squat.
Chance is 0.125. Scores are per recording (accuracy / macro F1).

| fold | test rec | real2real/deep |
| --- | --- | --- |
| mmfi_S31-S40 | 110 | 0.182 / 0.167 |
| room_E01 | 110 | 0.436 / 0.390 |
| room_E02 | 110 | 0.373 / 0.322 |
| room_E03 | 110 | 0.255 / 0.161 |
| room_E04 | 110 | 0.182 / 0.167 |
| room mean | | 0.311 / 0.260 |

## mmfi_S31-S40

### real2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 4 | 2 | 0 | 0 | 1 | 2 | 1 | 0 |
| front_lunge | 3 | 0 | 2 | 3 | 0 | 2 | 8 | 2 |
| jump_up | 2 | 0 | 7 | 0 | 0 | 1 | 0 | 0 |
| kick | 5 | 0 | 3 | 0 | 0 | 6 | 5 | 1 |
| mark_time | 1 | 0 | 5 | 1 | 2 | 1 | 0 | 0 |
| pick_up | 2 | 2 | 1 | 1 | 0 | 1 | 0 | 3 |
| side_lunge | 1 | 0 | 4 | 0 | 0 | 9 | 6 | 0 |
| squat | 4 | 1 | 0 | 1 | 0 | 1 | 3 | 0 |


## room_E01

### real2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 6 | 2 | 0 | 1 | 0 | 1 | 0 | 0 |
| front_lunge | 1 | 8 | 2 | 6 | 0 | 0 | 3 | 0 |
| jump_up | 0 | 0 | 9 | 0 | 1 | 0 | 0 | 0 |
| kick | 1 | 0 | 0 | 9 | 0 | 0 | 10 | 0 |
| mark_time | 2 | 1 | 2 | 2 | 2 | 1 | 0 | 0 |
| pick_up | 4 | 1 | 1 | 2 | 0 | 2 | 0 | 0 |
| side_lunge | 0 | 0 | 0 | 8 | 0 | 0 | 12 | 0 |
| squat | 0 | 1 | 1 | 3 | 1 | 0 | 4 | 0 |


## room_E02

### real2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 6 | 1 | 0 | 0 | 3 | 0 | 0 | 0 |
| front_lunge | 7 | 8 | 0 | 3 | 1 | 1 | 0 | 0 |
| jump_up | 2 | 1 | 6 | 0 | 1 | 0 | 0 | 0 |
| kick | 2 | 2 | 1 | 8 | 1 | 0 | 6 | 0 |
| mark_time | 4 | 0 | 2 | 1 | 0 | 2 | 0 | 1 |
| pick_up | 1 | 1 | 0 | 2 | 1 | 2 | 2 | 1 |
| side_lunge | 2 | 0 | 0 | 4 | 0 | 2 | 11 | 1 |
| squat | 1 | 1 | 0 | 1 | 1 | 3 | 3 | 0 |


## room_E03

### real2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 1 | 9 | 0 | 0 | 0 | 0 | 0 | 0 |
| front_lunge | 0 | 16 | 0 | 0 | 1 | 2 | 1 | 0 |
| jump_up | 0 | 5 | 0 | 1 | 1 | 1 | 2 | 0 |
| kick | 0 | 14 | 0 | 1 | 0 | 1 | 4 | 0 |
| mark_time | 1 | 8 | 0 | 0 | 0 | 0 | 1 | 0 |
| pick_up | 0 | 6 | 0 | 0 | 0 | 1 | 3 | 0 |
| side_lunge | 0 | 12 | 0 | 0 | 0 | 0 | 8 | 0 |
| squat | 0 | 6 | 0 | 0 | 0 | 1 | 2 | 1 |


## room_E04

### real2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 4 | 2 | 0 | 0 | 1 | 2 | 1 | 0 |
| front_lunge | 3 | 0 | 2 | 3 | 0 | 2 | 8 | 2 |
| jump_up | 2 | 0 | 7 | 0 | 0 | 1 | 0 | 0 |
| kick | 5 | 0 | 3 | 0 | 0 | 6 | 5 | 1 |
| mark_time | 1 | 0 | 5 | 1 | 2 | 1 | 0 | 0 |
| pick_up | 2 | 2 | 1 | 1 | 0 | 1 | 0 | 3 |
| side_lunge | 1 | 0 | 4 | 0 | 0 | 9 | 6 | 0 |
| squat | 4 | 1 | 0 | 1 | 0 | 1 | 3 | 0 |
