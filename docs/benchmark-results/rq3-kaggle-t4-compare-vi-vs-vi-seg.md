Split: dev, 60 truy vấn

| Chỉ số | N | A: vi | B: vi-seg | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 60 | 24 (40.0%) | 13 (21.7%) | 0 / 11 | 0.001 |
| keyframe_hit@5 | 60 | 45 (75.0%) | 44 (73.3%) | 5 / 6 | 1.0 |
| temporal_r@1_tiou0.5 | 60 | 11 (18.3%) | 5 (8.3%) | 5 / 11 | 0.2101 |
| temporal_r@5_tiou0.5 | 60 | 14 (23.3%) | 15 (25.0%) | 7 / 6 | 1.0 |
| temporal_r@5_tiou0.3 | 60 | 42 (70.0%) | 39 (65.0%) | 3 / 6 | 0.5078 |

mIoU top 1: A 0.260 → B 0.179 (B−A = -0.081)

### Nhóm: action

| Chỉ số | N | A: vi | B: vi-seg | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 36 | 14 (38.9%) | 7 (19.4%) | 0 / 7 | 0.0156 |
| keyframe_hit@5 | 36 | 27 (75.0%) | 23 (63.9%) | 2 / 6 | 0.2891 |
| temporal_r@1_tiou0.5 | 36 | 5 (13.9%) | 4 (11.1%) | 4 / 5 | 1.0 |
| temporal_r@5_tiou0.5 | 36 | 8 (22.2%) | 8 (22.2%) | 5 / 5 | 1.0 |
| temporal_r@5_tiou0.3 | 36 | 24 (66.7%) | 22 (61.1%) | 2 / 4 | 0.6875 |

### Nhóm: color

| Chỉ số | N | A: vi | B: vi-seg | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 6 | 2 (33.3%) | 1 (16.7%) | 0 / 1 | 1.0 |
| keyframe_hit@5 | 6 | 4 (66.7%) | 6 (100.0%) | 2 / 0 | 0.5 |
| temporal_r@1_tiou0.5 | 6 | 1 (16.7%) | 1 (16.7%) | 1 / 1 | 1.0 |
| temporal_r@5_tiou0.5 | 6 | 1 (16.7%) | 2 (33.3%) | 1 / 0 | 1.0 |
| temporal_r@5_tiou0.3 | 6 | 3 (50.0%) | 2 (33.3%) | 0 / 1 | 1.0 |

### Nhóm: context

| Chỉ số | N | A: vi | B: vi-seg | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 7 | 2 (28.6%) | 0 (0.0%) | 0 / 2 | 0.5 |
| keyframe_hit@5 | 7 | 4 (57.1%) | 4 (57.1%) | 0 / 0 | 1.0 |
| temporal_r@1_tiou0.5 | 7 | 1 (14.3%) | 0 (0.0%) | 0 / 1 | 1.0 |
| temporal_r@5_tiou0.5 | 7 | 1 (14.3%) | 2 (28.6%) | 1 / 0 | 1.0 |
| temporal_r@5_tiou0.3 | 7 | 6 (85.7%) | 5 (71.4%) | 0 / 1 | 1.0 |

### Nhóm: object

| Chỉ số | N | A: vi | B: vi-seg | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 9 | 6 (66.7%) | 5 (55.6%) | 0 / 1 | 1.0 |
| keyframe_hit@5 | 9 | 8 (88.9%) | 9 (100.0%) | 1 / 0 | 1.0 |
| temporal_r@1_tiou0.5 | 9 | 4 (44.4%) | 0 (0.0%) | 0 / 4 | 0.125 |
| temporal_r@5_tiou0.5 | 9 | 4 (44.4%) | 3 (33.3%) | 0 / 1 | 1.0 |
| temporal_r@5_tiou0.3 | 9 | 8 (88.9%) | 9 (100.0%) | 1 / 0 | 1.0 |

### Nhóm: short_event

| Chỉ số | N | A: vi | B: vi-seg | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 2 | 0 (0.0%) | 0 (0.0%) | 0 / 0 | 1.0 |
| keyframe_hit@5 | 2 | 2 (100.0%) | 2 (100.0%) | 0 / 0 | 1.0 |
| temporal_r@1_tiou0.5 | 2 | 0 (0.0%) | 0 (0.0%) | 0 / 0 | 1.0 |
| temporal_r@5_tiou0.5 | 2 | 0 (0.0%) | 0 (0.0%) | 0 / 0 | 1.0 |
| temporal_r@5_tiou0.3 | 2 | 1 (50.0%) | 1 (50.0%) | 0 / 0 | 1.0 |

p ≥ 0,05 nghĩa là chưa phân biệt được, không phải hai bên như nhau.
