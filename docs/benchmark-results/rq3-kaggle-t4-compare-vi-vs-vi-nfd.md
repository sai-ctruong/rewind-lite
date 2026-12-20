Split: dev, 60 truy vấn

| Chỉ số | N | A: vi | B: vi-nfd | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 60 | 24 (40.0%) | 6 (10.0%) | 3 / 21 | 0.0003 |
| keyframe_hit@5 | 60 | 45 (75.0%) | 36 (60.0%) | 8 / 17 | 0.1078 |
| temporal_r@1_tiou0.5 | 60 | 11 (18.3%) | 1 (1.7%) | 1 / 11 | 0.0063 |
| temporal_r@5_tiou0.5 | 60 | 14 (23.3%) | 8 (13.3%) | 6 / 12 | 0.2379 |
| temporal_r@5_tiou0.3 | 60 | 42 (70.0%) | 23 (38.3%) | 10 / 29 | 0.0034 |

mIoU top 1: A 0.260 → B 0.090 (B−A = -0.170)

### Nhóm: action

| Chỉ số | N | A: vi | B: vi-nfd | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 36 | 14 (38.9%) | 3 (8.3%) | 2 / 13 | 0.0074 |
| keyframe_hit@5 | 36 | 27 (75.0%) | 18 (50.0%) | 5 / 14 | 0.0636 |
| temporal_r@1_tiou0.5 | 36 | 5 (13.9%) | 0 (0.0%) | 0 / 5 | 0.0625 |
| temporal_r@5_tiou0.5 | 36 | 8 (22.2%) | 5 (13.9%) | 4 / 7 | 0.5488 |
| temporal_r@5_tiou0.3 | 36 | 24 (66.7%) | 10 (27.8%) | 5 / 19 | 0.0066 |

### Nhóm: color

| Chỉ số | N | A: vi | B: vi-nfd | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 6 | 2 (33.3%) | 0 (0.0%) | 0 / 2 | 0.5 |
| keyframe_hit@5 | 6 | 4 (66.7%) | 6 (100.0%) | 2 / 0 | 0.5 |
| temporal_r@1_tiou0.5 | 6 | 1 (16.7%) | 0 (0.0%) | 0 / 1 | 1.0 |
| temporal_r@5_tiou0.5 | 6 | 1 (16.7%) | 1 (16.7%) | 1 / 1 | 1.0 |
| temporal_r@5_tiou0.3 | 6 | 3 (50.0%) | 6 (100.0%) | 3 / 0 | 0.25 |

### Nhóm: context

| Chỉ số | N | A: vi | B: vi-nfd | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 7 | 2 (28.6%) | 1 (14.3%) | 1 / 2 | 1.0 |
| keyframe_hit@5 | 7 | 4 (57.1%) | 4 (57.1%) | 1 / 1 | 1.0 |
| temporal_r@1_tiou0.5 | 7 | 1 (14.3%) | 0 (0.0%) | 0 / 1 | 1.0 |
| temporal_r@5_tiou0.5 | 7 | 1 (14.3%) | 0 (0.0%) | 0 / 1 | 1.0 |
| temporal_r@5_tiou0.3 | 7 | 6 (85.7%) | 0 (0.0%) | 0 / 6 | 0.0312 |

### Nhóm: object

| Chỉ số | N | A: vi | B: vi-nfd | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 9 | 6 (66.7%) | 2 (22.2%) | 0 / 4 | 0.125 |
| keyframe_hit@5 | 9 | 8 (88.9%) | 7 (77.8%) | 0 / 1 | 1.0 |
| temporal_r@1_tiou0.5 | 9 | 4 (44.4%) | 1 (11.1%) | 1 / 4 | 0.375 |
| temporal_r@5_tiou0.5 | 9 | 4 (44.4%) | 2 (22.2%) | 1 / 3 | 0.625 |
| temporal_r@5_tiou0.3 | 9 | 8 (88.9%) | 6 (66.7%) | 1 / 3 | 0.625 |

### Nhóm: short_event

| Chỉ số | N | A: vi | B: vi-nfd | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 2 | 0 (0.0%) | 0 (0.0%) | 0 / 0 | 1.0 |
| keyframe_hit@5 | 2 | 2 (100.0%) | 1 (50.0%) | 0 / 1 | 1.0 |
| temporal_r@1_tiou0.5 | 2 | 0 (0.0%) | 0 (0.0%) | 0 / 0 | 1.0 |
| temporal_r@5_tiou0.5 | 2 | 0 (0.0%) | 0 (0.0%) | 0 / 0 | 1.0 |
| temporal_r@5_tiou0.3 | 2 | 1 (50.0%) | 1 (50.0%) | 1 / 1 | 1.0 |

p ≥ 0,05 nghĩa là chưa phân biệt được, không phải hai bên như nhau.
