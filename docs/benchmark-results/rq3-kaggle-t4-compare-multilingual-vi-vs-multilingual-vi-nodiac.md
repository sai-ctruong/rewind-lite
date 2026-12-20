Split: dev, 60 truy vấn

| Chỉ số | N | A: multilingual-vi | B: multilingual-vi-nodiac | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 60 | 15 (25.0%) | 19 (31.7%) | 9 / 5 | 0.424 |
| keyframe_hit@5 | 60 | 46 (76.7%) | 44 (73.3%) | 3 / 5 | 0.7266 |
| temporal_r@1_tiou0.5 | 60 | 8 (13.3%) | 8 (13.3%) | 6 / 6 | 1.0 |
| temporal_r@5_tiou0.5 | 60 | 13 (21.7%) | 9 (15.0%) | 5 / 9 | 0.424 |
| temporal_r@5_tiou0.3 | 60 | 29 (48.3%) | 25 (41.7%) | 10 / 14 | 0.5413 |

mIoU top 1: A 0.193 → B 0.177 (B−A = -0.016)

### Nhóm: action

| Chỉ số | N | A: multilingual-vi | B: multilingual-vi-nodiac | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 36 | 10 (27.8%) | 11 (30.6%) | 4 / 3 | 1.0 |
| keyframe_hit@5 | 36 | 26 (72.2%) | 25 (69.4%) | 2 / 3 | 1.0 |
| temporal_r@1_tiou0.5 | 36 | 4 (11.1%) | 5 (13.9%) | 4 / 3 | 1.0 |
| temporal_r@5_tiou0.5 | 36 | 9 (25.0%) | 6 (16.7%) | 3 / 6 | 0.5078 |
| temporal_r@5_tiou0.3 | 36 | 19 (52.8%) | 12 (33.3%) | 3 / 10 | 0.0923 |

### Nhóm: color

| Chỉ số | N | A: multilingual-vi | B: multilingual-vi-nodiac | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 6 | 1 (16.7%) | 5 (83.3%) | 4 / 0 | 0.125 |
| keyframe_hit@5 | 6 | 6 (100.0%) | 6 (100.0%) | 0 / 0 | 1.0 |
| temporal_r@1_tiou0.5 | 6 | 1 (16.7%) | 1 (16.7%) | 1 / 1 | 1.0 |
| temporal_r@5_tiou0.5 | 6 | 1 (16.7%) | 1 (16.7%) | 1 / 1 | 1.0 |
| temporal_r@5_tiou0.3 | 6 | 1 (16.7%) | 3 (50.0%) | 3 / 1 | 0.625 |

### Nhóm: context

| Chỉ số | N | A: multilingual-vi | B: multilingual-vi-nodiac | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 7 | 1 (14.3%) | 0 (0.0%) | 0 / 1 | 1.0 |
| keyframe_hit@5 | 7 | 3 (42.9%) | 3 (42.9%) | 1 / 1 | 1.0 |
| temporal_r@1_tiou0.5 | 7 | 1 (14.3%) | 0 (0.0%) | 0 / 1 | 1.0 |
| temporal_r@5_tiou0.5 | 7 | 1 (14.3%) | 0 (0.0%) | 0 / 1 | 1.0 |
| temporal_r@5_tiou0.3 | 7 | 2 (28.6%) | 3 (42.9%) | 2 / 1 | 1.0 |

### Nhóm: object

| Chỉ số | N | A: multilingual-vi | B: multilingual-vi-nodiac | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 9 | 3 (33.3%) | 3 (33.3%) | 1 / 1 | 1.0 |
| keyframe_hit@5 | 9 | 9 (100.0%) | 8 (88.9%) | 0 / 1 | 1.0 |
| temporal_r@1_tiou0.5 | 9 | 2 (22.2%) | 2 (22.2%) | 1 / 1 | 1.0 |
| temporal_r@5_tiou0.5 | 9 | 2 (22.2%) | 2 (22.2%) | 1 / 1 | 1.0 |
| temporal_r@5_tiou0.3 | 9 | 6 (66.7%) | 5 (55.6%) | 1 / 2 | 1.0 |

### Nhóm: short_event

| Chỉ số | N | A: multilingual-vi | B: multilingual-vi-nodiac | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 2 | 0 (0.0%) | 0 (0.0%) | 0 / 0 | 1.0 |
| keyframe_hit@5 | 2 | 2 (100.0%) | 2 (100.0%) | 0 / 0 | 1.0 |
| temporal_r@1_tiou0.5 | 2 | 0 (0.0%) | 0 (0.0%) | 0 / 0 | 1.0 |
| temporal_r@5_tiou0.5 | 2 | 0 (0.0%) | 0 (0.0%) | 0 / 0 | 1.0 |
| temporal_r@5_tiou0.3 | 2 | 1 (50.0%) | 2 (100.0%) | 1 / 0 | 1.0 |

p ≥ 0,05 nghĩa là chưa phân biệt được, không phải hai bên như nhau.
