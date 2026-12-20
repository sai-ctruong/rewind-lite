Split: dev, 50 truy vấn (đã loại 10: v2-vi-009, v2-vi-018, v2-vi-034, v2-vi-042, v2-vi-044, v2-vi-046, v2-vi-050, v2-vi-058, v2-vi-071, v2-vi-073)

| Chỉ số | N | A: multilingual-vi | B: multilingual-vi-seg | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 50 | 10 (20.0%) | 7 (14.0%) | 1 / 4 | 0.375 |
| keyframe_hit@5 | 50 | 37 (74.0%) | 37 (74.0%) | 2 / 2 | 1.0 |
| temporal_r@1_tiou0.5 | 50 | 6 (12.0%) | 6 (12.0%) | 4 / 4 | 1.0 |
| temporal_r@5_tiou0.5 | 50 | 10 (20.0%) | 17 (34.0%) | 13 / 6 | 0.1671 |
| temporal_r@5_tiou0.3 | 50 | 24 (48.0%) | 28 (56.0%) | 10 / 6 | 0.4545 |

mIoU top 1: A 0.176 → B 0.149 (B−A = -0.027)

p ≥ 0,05 nghĩa là chưa phân biệt được, không phải hai bên như nhau.
