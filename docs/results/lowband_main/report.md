# MM-Fi: sim-to-real and real-to-real

Simulated recordings: 1760. Real recordings: 440. Classes: bow, front_lunge, jump_up, kick, mark_time, pick_up, side_lunge, squat.
Chance is 0.125. Scores are per recording (accuracy / macro F1).

| fold | test rec | sim2real/baseline | sim2real/deep | real2real/baseline | real2real/deep |
| --- | --- | --- | --- | --- | --- |
| room_E01 | 110 | 0.118 / 0.124 | 0.155 / 0.069 | 0.173 / 0.160 | 0.318 / 0.345 |
| room_E02 | 110 | 0.136 / 0.090 | 0.127 / 0.051 | 0.155 / 0.164 | 0.318 / 0.287 |
| room_E03 | 110 | 0.118 / 0.084 | 0.136 / 0.061 | 0.227 / 0.155 | 0.327 / 0.275 |
| room_E04 | 110 | 0.100 / 0.061 | 0.091 / 0.025 | 0.173 / 0.174 | 0.218 / 0.210 |
| room mean | | 0.118 / 0.090 | 0.127 / 0.051 | 0.182 / 0.163 | 0.295 / 0.279 |

## room_E01

### sim2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 0 | 0 | 1 | 0 | 2 | 7 | 0 | 0 |
| front_lunge | 2 | 0 | 0 | 2 | 0 | 5 | 8 | 3 |
| jump_up | 0 | 1 | 4 | 1 | 1 | 2 | 1 | 0 |
| kick | 3 | 2 | 1 | 1 | 0 | 8 | 1 | 4 |
| mark_time | 0 | 0 | 1 | 5 | 1 | 2 | 0 | 1 |
| pick_up | 1 | 0 | 0 | 3 | 1 | 4 | 0 | 1 |
| side_lunge | 2 | 1 | 0 | 1 | 0 | 9 | 3 | 4 |
| squat | 1 | 1 | 0 | 4 | 0 | 2 | 2 | 0 |

### sim2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| front_lunge | 5 | 0 | 0 | 0 | 15 | 0 | 0 | 0 |
| jump_up | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| kick | 1 | 0 | 0 | 7 | 12 | 0 | 0 | 0 |
| mark_time | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| pick_up | 0 | 0 | 0 | 1 | 9 | 0 | 0 | 0 |
| side_lunge | 0 | 0 | 0 | 11 | 9 | 0 | 0 | 0 |
| squat | 3 | 0 | 0 | 5 | 2 | 0 | 0 | 0 |

### real2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 1 | 0 | 3 | 0 | 3 | 0 | 3 | 0 |
| front_lunge | 0 | 5 | 3 | 0 | 3 | 3 | 0 | 6 |
| jump_up | 0 | 0 | 6 | 0 | 1 | 1 | 1 | 1 |
| kick | 0 | 5 | 2 | 2 | 4 | 1 | 0 | 6 |
| mark_time | 0 | 0 | 7 | 0 | 1 | 1 | 0 | 1 |
| pick_up | 0 | 2 | 4 | 0 | 3 | 1 | 0 | 0 |
| side_lunge | 0 | 9 | 1 | 0 | 2 | 2 | 1 | 5 |
| squat | 0 | 3 | 3 | 0 | 0 | 2 | 0 | 2 |

### real2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 4 | 2 | 0 | 1 | 0 | 2 | 0 | 1 |
| front_lunge | 1 | 6 | 1 | 2 | 2 | 3 | 0 | 5 |
| jump_up | 0 | 0 | 5 | 2 | 1 | 0 | 2 | 0 |
| kick | 1 | 2 | 0 | 6 | 0 | 5 | 6 | 0 |
| mark_time | 0 | 1 | 1 | 0 | 6 | 0 | 2 | 0 |
| pick_up | 0 | 1 | 0 | 5 | 0 | 1 | 1 | 2 |
| side_lunge | 0 | 3 | 2 | 6 | 0 | 4 | 5 | 0 |
| squat | 1 | 6 | 0 | 0 | 0 | 1 | 0 | 2 |


## room_E02

### sim2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 5 | 0 | 0 | 0 | 1 | 4 | 0 | 0 |
| front_lunge | 10 | 0 | 0 | 2 | 0 | 5 | 1 | 2 |
| jump_up | 1 | 0 | 0 | 4 | 1 | 3 | 0 | 1 |
| kick | 3 | 0 | 0 | 2 | 1 | 14 | 0 | 0 |
| mark_time | 3 | 0 | 0 | 2 | 0 | 4 | 1 | 0 |
| pick_up | 1 | 0 | 1 | 0 | 0 | 7 | 0 | 1 |
| side_lunge | 6 | 0 | 0 | 0 | 1 | 11 | 0 | 2 |
| squat | 0 | 0 | 0 | 0 | 0 | 7 | 2 | 1 |

### sim2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 0 | 0 | 0 | 1 | 9 | 0 | 0 | 0 |
| front_lunge | 0 | 0 | 0 | 5 | 15 | 0 | 0 | 0 |
| jump_up | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| kick | 1 | 0 | 0 | 4 | 15 | 0 | 0 | 0 |
| mark_time | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| pick_up | 0 | 0 | 0 | 1 | 9 | 0 | 0 | 0 |
| side_lunge | 0 | 0 | 0 | 4 | 16 | 0 | 0 | 0 |
| squat | 0 | 0 | 0 | 3 | 7 | 0 | 0 | 0 |

### real2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 6 | 0 | 0 | 0 | 2 | 0 | 2 | 0 |
| front_lunge | 8 | 3 | 0 | 0 | 2 | 1 | 5 | 1 |
| jump_up | 4 | 0 | 2 | 0 | 4 | 0 | 0 | 0 |
| kick | 9 | 4 | 0 | 0 | 4 | 0 | 3 | 0 |
| mark_time | 4 | 2 | 0 | 0 | 3 | 0 | 1 | 0 |
| pick_up | 4 | 1 | 0 | 1 | 1 | 2 | 1 | 0 |
| side_lunge | 10 | 5 | 1 | 0 | 2 | 2 | 0 | 0 |
| squat | 3 | 3 | 0 | 0 | 1 | 0 | 2 | 1 |

### real2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 7 | 0 | 0 | 0 | 1 | 0 | 2 | 0 |
| front_lunge | 5 | 5 | 0 | 4 | 0 | 2 | 3 | 1 |
| jump_up | 2 | 0 | 4 | 0 | 3 | 1 | 0 | 0 |
| kick | 3 | 4 | 1 | 8 | 1 | 1 | 2 | 0 |
| mark_time | 3 | 0 | 2 | 0 | 4 | 0 | 1 | 0 |
| pick_up | 0 | 3 | 0 | 3 | 1 | 0 | 3 | 0 |
| side_lunge | 2 | 1 | 3 | 7 | 1 | 0 | 6 | 0 |
| squat | 1 | 5 | 1 | 1 | 1 | 0 | 0 | 1 |


## room_E03

### sim2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 8 | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| front_lunge | 12 | 0 | 0 | 3 | 2 | 1 | 1 | 1 |
| jump_up | 6 | 0 | 0 | 2 | 0 | 0 | 0 | 2 |
| kick | 16 | 0 | 0 | 2 | 0 | 0 | 0 | 2 |
| mark_time | 7 | 0 | 0 | 2 | 1 | 0 | 0 | 0 |
| pick_up | 5 | 0 | 0 | 3 | 0 | 1 | 0 | 1 |
| side_lunge | 13 | 0 | 0 | 4 | 1 | 1 | 0 | 1 |
| squat | 4 | 0 | 0 | 2 | 1 | 2 | 0 | 1 |

### sim2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| front_lunge | 1 | 0 | 0 | 4 | 15 | 0 | 0 | 0 |
| jump_up | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| kick | 0 | 0 | 0 | 5 | 15 | 0 | 0 | 0 |
| mark_time | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| pick_up | 0 | 0 | 0 | 1 | 9 | 0 | 0 | 0 |
| side_lunge | 0 | 0 | 0 | 3 | 17 | 0 | 0 | 0 |
| squat | 0 | 0 | 0 | 1 | 9 | 0 | 0 | 0 |

### real2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 5 | 1 | 1 | 0 | 1 | 0 | 2 | 0 |
| front_lunge | 3 | 5 | 4 | 0 | 1 | 0 | 7 | 0 |
| jump_up | 0 | 2 | 2 | 0 | 0 | 0 | 5 | 1 |
| kick | 5 | 1 | 2 | 0 | 0 | 0 | 12 | 0 |
| mark_time | 3 | 3 | 3 | 0 | 1 | 0 | 0 | 0 |
| pick_up | 2 | 0 | 2 | 0 | 1 | 0 | 5 | 0 |
| side_lunge | 3 | 0 | 5 | 0 | 0 | 0 | 12 | 0 |
| squat | 1 | 1 | 3 | 1 | 1 | 0 | 3 | 0 |

### real2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 1 | 4 | 0 | 1 | 2 | 0 | 2 | 0 |
| front_lunge | 2 | 13 | 0 | 1 | 2 | 1 | 1 | 0 |
| jump_up | 0 | 3 | 1 | 2 | 3 | 0 | 1 | 0 |
| kick | 1 | 4 | 0 | 8 | 1 | 1 | 3 | 2 |
| mark_time | 1 | 4 | 1 | 0 | 3 | 1 | 0 | 0 |
| pick_up | 2 | 4 | 0 | 0 | 0 | 3 | 1 | 0 |
| side_lunge | 2 | 3 | 0 | 7 | 0 | 2 | 6 | 0 |
| squat | 0 | 5 | 0 | 1 | 0 | 0 | 3 | 1 |


## room_E04

### sim2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 6 | 0 | 0 | 1 | 0 | 1 | 1 | 1 |
| front_lunge | 4 | 0 | 0 | 0 | 0 | 12 | 1 | 3 |
| jump_up | 2 | 0 | 0 | 4 | 2 | 2 | 0 | 0 |
| kick | 10 | 0 | 0 | 2 | 0 | 8 | 0 | 0 |
| mark_time | 1 | 0 | 0 | 2 | 0 | 5 | 1 | 1 |
| pick_up | 4 | 0 | 0 | 0 | 0 | 3 | 2 | 1 |
| side_lunge | 7 | 0 | 0 | 1 | 0 | 11 | 0 | 1 |
| squat | 3 | 0 | 1 | 2 | 0 | 4 | 0 | 0 |

### sim2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 0 | 0 | 0 | 6 | 4 | 0 | 0 | 0 |
| front_lunge | 1 | 0 | 0 | 6 | 13 | 0 | 0 | 0 |
| jump_up | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| kick | 0 | 0 | 0 | 0 | 20 | 0 | 0 | 0 |
| mark_time | 0 | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| pick_up | 0 | 0 | 0 | 5 | 5 | 0 | 0 | 0 |
| side_lunge | 0 | 0 | 0 | 1 | 19 | 0 | 0 | 0 |
| squat | 0 | 0 | 0 | 2 | 8 | 0 | 0 | 0 |

### real2real/baseline

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 3 | 0 | 1 | 0 | 0 | 2 | 1 | 3 |
| front_lunge | 3 | 0 | 1 | 7 | 0 | 1 | 7 | 1 |
| jump_up | 4 | 0 | 6 | 0 | 0 | 0 | 0 | 0 |
| kick | 6 | 0 | 1 | 1 | 0 | 5 | 3 | 4 |
| mark_time | 3 | 0 | 3 | 1 | 1 | 0 | 0 | 2 |
| pick_up | 3 | 1 | 0 | 0 | 0 | 2 | 1 | 3 |
| side_lunge | 7 | 0 | 2 | 6 | 0 | 0 | 4 | 1 |
| squat | 3 | 0 | 3 | 1 | 0 | 0 | 1 | 2 |

### real2real/deep

| true \ pred | bow | front_lunge | jump_up | kick | mark_time | pick_up | side_lunge | squat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bow | 5 | 1 | 0 | 3 | 0 | 1 | 0 | 0 |
| front_lunge | 6 | 3 | 0 | 3 | 0 | 4 | 0 | 4 |
| jump_up | 3 | 0 | 1 | 1 | 1 | 1 | 3 | 0 |
| kick | 7 | 1 | 0 | 5 | 1 | 3 | 3 | 0 |
| mark_time | 2 | 0 | 0 | 1 | 3 | 2 | 0 | 2 |
| pick_up | 3 | 1 | 0 | 2 | 0 | 0 | 4 | 0 |
| side_lunge | 6 | 0 | 1 | 2 | 1 | 4 | 6 | 0 |
| squat | 5 | 0 | 0 | 2 | 0 | 1 | 1 | 1 |
