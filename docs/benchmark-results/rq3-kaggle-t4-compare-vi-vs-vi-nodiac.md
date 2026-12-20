Split: dev, 60 truy vấn

| Chỉ số | N | A: vi | B: vi-nodiac | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 60 | 24 (40.0%) | 15 (25.0%) | 5 / 14 | 0.0636 |
| keyframe_hit@5 | 60 | 45 (75.0%) | 44 (73.3%) | 9 / 10 | 1.0 |
| temporal_r@1_tiou0.5 | 60 | 11 (18.3%) | 13 (21.7%) | 9 / 7 | 0.8036 |
| temporal_r@5_tiou0.5 | 60 | 14 (23.3%) | 22 (36.7%) | 13 / 5 | 0.0963 |
| temporal_r@5_tiou0.3 | 60 | 42 (70.0%) | 37 (61.7%) | 8 / 13 | 0.3833 |

mIoU top 1: A 0.260 → B 0.211 (B−A = -0.049)

### Nhóm: action

| Chỉ số | N | A: vi | B: vi-nodiac | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 36 | 14 (38.9%) | 6 (16.7%) | 3 / 11 | 0.0574 |
| keyframe_hit@5 | 36 | 27 (75.0%) | 23 (63.9%) | 3 / 7 | 0.3438 |
| temporal_r@1_tiou0.5 | 36 | 5 (13.9%) | 5 (13.9%) | 4 / 4 | 1.0 |
| temporal_r@5_tiou0.5 | 36 | 8 (22.2%) | 13 (36.1%) | 7 / 2 | 0.1797 |
| temporal_r@5_tiou0.3 | 36 | 24 (66.7%) | 22 (61.1%) | 5 / 7 | 0.7744 |

### Nhóm: color

| Chỉ số | N | A: vi | B: vi-nodiac | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 6 | 2 (33.3%) | 3 (50.0%) | 1 / 0 | 1.0 |
| keyframe_hit@5 | 6 | 4 (66.7%) | 6 (100.0%) | 2 / 0 | 0.5 |
| temporal_r@1_tiou0.5 | 6 | 1 (16.7%) | 3 (50.0%) | 2 / 0 | 0.5 |
| temporal_r@5_tiou0.5 | 6 | 1 (16.7%) | 3 (50.0%) | 2 / 0 | 0.5 |
| temporal_r@5_tiou0.3 | 6 | 3 (50.0%) | 3 (50.0%) | 1 / 1 | 1.0 |

### Nhóm: context

| Chỉ số | N | A: vi | B: vi-nodiac | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 7 | 2 (28.6%) | 1 (14.3%) | 0 / 1 | 1.0 |
| keyframe_hit@5 | 7 | 4 (57.1%) | 6 (85.7%) | 3 / 1 | 0.625 |
| temporal_r@1_tiou0.5 | 7 | 1 (14.3%) | 0 (0.0%) | 0 / 1 | 1.0 |
| temporal_r@5_tiou0.5 | 7 | 1 (14.3%) | 1 (14.3%) | 1 / 1 | 1.0 |
| temporal_r@5_tiou0.3 | 7 | 6 (85.7%) | 4 (57.1%) | 1 / 3 | 0.625 |

### Nhóm: object

| Chỉ số | N | A: vi | B: vi-nodiac | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 9 | 6 (66.7%) | 5 (55.6%) | 1 / 2 | 1.0 |
| keyframe_hit@5 | 9 | 8 (88.9%) | 8 (88.9%) | 1 / 1 | 1.0 |
| temporal_r@1_tiou0.5 | 9 | 4 (44.4%) | 5 (55.6%) | 3 / 2 | 1.0 |
| temporal_r@5_tiou0.5 | 9 | 4 (44.4%) | 5 (55.6%) | 3 / 2 | 1.0 |
| temporal_r@5_tiou0.3 | 9 | 8 (88.9%) | 8 (88.9%) | 1 / 1 | 1.0 |

### Nhóm: short_event

| Chỉ số | N | A: vi | B: vi-nodiac | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 2 | 0 (0.0%) | 0 (0.0%) | 0 / 0 | 1.0 |
| keyframe_hit@5 | 2 | 2 (100.0%) | 1 (50.0%) | 0 / 1 | 1.0 |
| temporal_r@1_tiou0.5 | 2 | 0 (0.0%) | 0 (0.0%) | 0 / 0 | 1.0 |
| temporal_r@5_tiou0.5 | 2 | 0 (0.0%) | 0 (0.0%) | 0 / 0 | 1.0 |
| temporal_r@5_tiou0.3 | 2 | 1 (50.0%) | 0 (0.0%) | 0 / 1 | 1.0 |

p ≥ 0,05 nghĩa là chưa phân biệt được, không phải hai bên như nhau.
