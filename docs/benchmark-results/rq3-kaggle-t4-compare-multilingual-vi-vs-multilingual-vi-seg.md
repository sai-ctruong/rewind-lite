Split: dev, 60 truy vấn

| Chỉ số | N | A: multilingual-vi | B: multilingual-vi-seg | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 60 | 15 (25.0%) | 12 (20.0%) | 2 / 5 | 0.4531 |
| keyframe_hit@5 | 60 | 46 (76.7%) | 45 (75.0%) | 2 / 3 | 1.0 |
| temporal_r@1_tiou0.5 | 60 | 8 (13.3%) | 9 (15.0%) | 5 / 4 | 1.0 |
| temporal_r@5_tiou0.5 | 60 | 13 (21.7%) | 21 (35.0%) | 14 / 6 | 0.1153 |
| temporal_r@5_tiou0.3 | 60 | 29 (48.3%) | 33 (55.0%) | 11 / 7 | 0.4807 |

mIoU top 1: A 0.193 → B 0.163 (B−A = -0.030)

### Nhóm: action

| Chỉ số | N | A: multilingual-vi | B: multilingual-vi-seg | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 36 | 10 (27.8%) | 9 (25.0%) | 1 / 2 | 1.0 |
| keyframe_hit@5 | 36 | 26 (72.2%) | 27 (75.0%) | 2 / 1 | 1.0 |
| temporal_r@1_tiou0.5 | 36 | 4 (11.1%) | 6 (16.7%) | 3 / 1 | 0.625 |
| temporal_r@5_tiou0.5 | 36 | 9 (25.0%) | 14 (38.9%) | 8 / 3 | 0.2266 |
| temporal_r@5_tiou0.3 | 36 | 19 (52.8%) | 22 (61.1%) | 8 / 5 | 0.5811 |

### Nhóm: color

| Chỉ số | N | A: multilingual-vi | B: multilingual-vi-seg | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 6 | 1 (16.7%) | 2 (33.3%) | 1 / 0 | 1.0 |
| keyframe_hit@5 | 6 | 6 (100.0%) | 6 (100.0%) | 0 / 0 | 1.0 |
| temporal_r@1_tiou0.5 | 6 | 1 (16.7%) | 0 (0.0%) | 0 / 1 | 1.0 |
| temporal_r@5_tiou0.5 | 6 | 1 (16.7%) | 0 (0.0%) | 0 / 1 | 1.0 |
| temporal_r@5_tiou0.3 | 6 | 1 (16.7%) | 1 (16.7%) | 0 / 0 | 1.0 |

### Nhóm: context

| Chỉ số | N | A: multilingual-vi | B: multilingual-vi-seg | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 7 | 1 (14.3%) | 0 (0.0%) | 0 / 1 | 1.0 |
| keyframe_hit@5 | 7 | 3 (42.9%) | 2 (28.6%) | 0 / 1 | 1.0 |
| temporal_r@1_tiou0.5 | 7 | 1 (14.3%) | 0 (0.0%) | 0 / 1 | 1.0 |
| temporal_r@5_tiou0.5 | 7 | 1 (14.3%) | 2 (28.6%) | 2 / 1 | 1.0 |
| temporal_r@5_tiou0.3 | 7 | 2 (28.6%) | 2 (28.6%) | 1 / 1 | 1.0 |

### Nhóm: object

| Chỉ số | N | A: multilingual-vi | B: multilingual-vi-seg | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 9 | 3 (33.3%) | 1 (11.1%) | 0 / 2 | 0.5 |
| keyframe_hit@5 | 9 | 9 (100.0%) | 8 (88.9%) | 0 / 1 | 1.0 |
| temporal_r@1_tiou0.5 | 9 | 2 (22.2%) | 3 (33.3%) | 2 / 1 | 1.0 |
| temporal_r@5_tiou0.5 | 9 | 2 (22.2%) | 5 (55.6%) | 4 / 1 | 0.375 |
| temporal_r@5_tiou0.3 | 9 | 6 (66.7%) | 7 (77.8%) | 2 / 1 | 1.0 |

### Nhóm: short_event

| Chỉ số | N | A: multilingual-vi | B: multilingual-vi-seg | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 2 | 0 (0.0%) | 0 (0.0%) | 0 / 0 | 1.0 |
| keyframe_hit@5 | 2 | 2 (100.0%) | 2 (100.0%) | 0 / 0 | 1.0 |
| temporal_r@1_tiou0.5 | 2 | 0 (0.0%) | 0 (0.0%) | 0 / 0 | 1.0 |
| temporal_r@5_tiou0.5 | 2 | 0 (0.0%) | 0 (0.0%) | 0 / 0 | 1.0 |
| temporal_r@5_tiou0.3 | 2 | 1 (50.0%) | 1 (50.0%) | 0 / 0 | 1.0 |

p ≥ 0,05 nghĩa là chưa phân biệt được, không phải hai bên như nhau.
