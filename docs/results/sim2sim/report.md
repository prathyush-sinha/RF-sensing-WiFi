# MM-Fi: sim-to-real and real-to-real

Simulated recordings: 1760. Real recordings: 440. Classes: bow, front_lunge, jump_up, kick, mark_time, pick_up, side_lunge, squat.
Chance is 0.125. Scores are per recording (accuracy / macro F1).

| fold | test rec | sim2sim/deep |
| --- | --- | --- |
| room_E01 | 110 | 0.727 / 0.700 |
| room_E02 | 110 | 0.682 / 0.662 |
| room_E03 | 110 | 0.791 / 0.769 |
| room_E04 | 110 | 0.700 / 0.661 |
| room mean | | 0.725 / 0.698 |

## room_E01

### sim2sim/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 7 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| front_lunge | 0 | 16 | 0 | 0 | 1 | 0 | 2 | 1 |
| jump_up | 1 | 0 | 8 | 1 | 0 | 0 | 0 | 0 |
| kick | 0 | 0 | 1 | 16 | 0 | 2 | 1 | 0 |
| mark_time | 1 | 0 | 1 | 0 | 7 | 1 | 0 | 0 |
| pick_up | 1 | 1 | 1 | 1 | 1 | 5 | 0 | 0 |
| side_lunge | 3 | 0 | 0 | 1 | 0 | 0 | 15 | 1 |
| squat | 1 | 0 | 2 | 0 | 1 | 0 | 0 | 6 |


## room_E02

### sim2sim/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 6 | 0 | 0 | 1 | 0 | 1 | 0 | 2 |
| front_lunge | 0 | 15 | 1 | 0 | 0 | 0 | 2 | 2 |
| jump_up | 0 | 0 | 8 | 1 | 0 | 0 | 0 | 1 |
| kick | 0 | 1 | 0 | 18 | 0 | 0 | 1 | 0 |
| mark_time | 1 | 0 | 0 | 2 | 7 | 0 | 0 | 0 |
| pick_up | 0 | 0 | 0 | 5 | 1 | 4 | 0 | 0 |
| side_lunge | 1 | 1 | 1 | 3 | 0 | 3 | 11 | 0 |
| squat | 2 | 0 | 1 | 0 | 1 | 0 | 0 | 6 |


## room_E03

### sim2sim/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 9 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| front_lunge | 1 | 15 | 0 | 0 | 1 | 1 | 2 | 0 |
| jump_up | 0 | 0 | 8 | 0 | 1 | 0 | 0 | 1 |
| kick | 0 | 0 | 2 | 17 | 0 | 0 | 1 | 0 |
| mark_time | 0 | 0 | 1 | 0 | 9 | 0 | 0 | 0 |
| pick_up | 1 | 0 | 2 | 0 | 0 | 5 | 2 | 0 |
| side_lunge | 1 | 1 | 0 | 0 | 0 | 0 | 17 | 1 |
| squat | 1 | 0 | 1 | 0 | 1 | 0 | 0 | 7 |


## room_E04

### sim2sim/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 7 | 0 | 1 | 0 | 0 | 0 | 0 | 2 |
| front_lunge | 0 | 15 | 0 | 2 | 0 | 0 | 3 | 0 |
| jump_up | 2 | 0 | 7 | 1 | 0 | 0 | 0 | 0 |
| kick | 0 | 0 | 0 | 15 | 2 | 1 | 2 | 0 |
| mark_time | 0 | 0 | 1 | 0 | 9 | 0 | 0 | 0 |
| pick_up | 5 | 0 | 2 | 1 | 0 | 2 | 0 | 0 |
| side_lunge | 0 | 1 | 0 | 1 | 0 | 1 | 16 | 1 |
| squat | 3 | 0 | 0 | 0 | 1 | 0 | 0 | 6 |
