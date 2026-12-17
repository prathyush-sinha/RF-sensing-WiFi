# MM-Fi: sim-to-real and real-to-real

Simulated recordings: 0. Real recordings: 440. Classes: bow, front_lunge, jump_up, kick, mark_time, pick_up, side_lunge, squat.
Chance is 0.125. Scores are per recording (accuracy / macro F1).

| fold | test rec | real2real/baseline |
| --- | --- | --- |
| mmfi_S31-S40 | 110 | 0.164 / 0.123 |
| room_E01 | 110 | 0.191 / 0.172 |
| room_E02 | 110 | 0.218 / 0.204 |
| room_E03 | 110 | 0.136 / 0.091 |
| room_E04 | 110 | 0.164 / 0.123 |
| room mean | | 0.177 / 0.148 |

## mmfi_S31-S40

### real2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 6 | 0 | 1 | 0 | 1 | 1 | 1 | 0 |
| front_lunge | 4 | 0 | 2 | 0 | 1 | 3 | 10 | 0 |
| jump_up | 1 | 0 | 6 | 1 | 0 | 0 | 2 | 0 |
| kick | 1 | 0 | 11 | 0 | 0 | 3 | 5 | 0 |
| mark_time | 3 | 0 | 4 | 0 | 0 | 0 | 2 | 1 |
| pick_up | 3 | 0 | 2 | 0 | 1 | 0 | 4 | 0 |
| side_lunge | 0 | 0 | 11 | 0 | 0 | 4 | 5 | 0 |
| squat | 4 | 0 | 2 | 1 | 1 | 0 | 1 | 1 |


## room_E01

### real2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 6 | 0 | 3 | 0 | 1 | 0 | 0 | 0 |
| front_lunge | 5 | 0 | 1 | 2 | 7 | 5 | 0 | 0 |
| jump_up | 0 | 0 | 7 | 2 | 0 | 1 | 0 | 0 |
| kick | 1 | 0 | 4 | 3 | 5 | 5 | 1 | 1 |
| mark_time | 0 | 0 | 7 | 0 | 2 | 0 | 0 | 1 |
| pick_up | 1 | 1 | 5 | 0 | 1 | 1 | 1 | 0 |
| side_lunge | 0 | 0 | 2 | 6 | 4 | 6 | 2 | 0 |
| squat | 0 | 0 | 5 | 2 | 0 | 3 | 0 | 0 |


## room_E02

### real2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 7 | 1 | 0 | 0 | 1 | 0 | 1 | 0 |
| front_lunge | 11 | 5 | 0 | 0 | 2 | 0 | 2 | 0 |
| jump_up | 1 | 0 | 4 | 1 | 3 | 0 | 1 | 0 |
| kick | 5 | 5 | 3 | 0 | 2 | 2 | 2 | 1 |
| mark_time | 4 | 2 | 1 | 0 | 1 | 0 | 2 | 0 |
| pick_up | 2 | 1 | 1 | 0 | 0 | 2 | 3 | 1 |
| side_lunge | 5 | 4 | 1 | 2 | 3 | 1 | 4 | 0 |
| squat | 1 | 2 | 0 | 0 | 0 | 3 | 3 | 1 |


## room_E03

### real2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 6 | 3 | 1 | 0 | 0 | 0 | 0 | 0 |
| front_lunge | 11 | 5 | 1 | 0 | 0 | 0 | 2 | 1 |
| jump_up | 1 | 4 | 2 | 1 | 0 | 0 | 2 | 0 |
| kick | 5 | 10 | 2 | 0 | 0 | 0 | 1 | 2 |
| mark_time | 5 | 3 | 2 | 0 | 0 | 0 | 0 | 0 |
| pick_up | 5 | 4 | 0 | 0 | 1 | 0 | 0 | 0 |
| side_lunge | 4 | 9 | 2 | 0 | 0 | 0 | 2 | 3 |
| squat | 6 | 2 | 1 | 0 | 0 | 1 | 0 | 0 |


## room_E04

### real2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 6 | 0 | 1 | 0 | 1 | 1 | 1 | 0 |
| front_lunge | 4 | 0 | 2 | 0 | 1 | 3 | 10 | 0 |
| jump_up | 1 | 0 | 6 | 1 | 0 | 0 | 2 | 0 |
| kick | 1 | 0 | 11 | 0 | 0 | 3 | 5 | 0 |
| mark_time | 3 | 0 | 4 | 0 | 0 | 0 | 2 | 1 |
| pick_up | 3 | 0 | 2 | 0 | 1 | 0 | 4 | 0 |
| side_lunge | 0 | 0 | 11 | 0 | 0 | 4 | 5 | 0 |
| squat | 4 | 0 | 2 | 1 | 1 | 0 | 1 | 1 |
