Split: dev, 50 truy vấn (đã loại 10: v2-vi-009, v2-vi-018, v2-vi-034, v2-vi-042, v2-vi-044, v2-vi-046, v2-vi-050, v2-vi-058, v2-vi-071, v2-vi-073)

| Chỉ số | N | A: multilingual-vi | B: multilingual-vi-nodiac | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 50 | 10 (20.0%) | 16 (32.0%) | 9 / 3 | 0.146 |
| keyframe_hit@5 | 50 | 37 (74.0%) | 36 (72.0%) | 2 / 3 | 1.0 |
| temporal_r@1_tiou0.5 | 50 | 6 (12.0%) | 7 (14.0%) | 5 / 4 | 1.0 |
| temporal_r@5_tiou0.5 | 50 | 10 (20.0%) | 8 (16.0%) | 4 / 6 | 0.7539 |
| temporal_r@5_tiou0.3 | 50 | 24 (48.0%) | 22 (44.0%) | 7 / 9 | 0.8036 |

mIoU top 1: A 0.176 → B 0.191 (B−A = +0.016)

p ≥ 0,05 nghĩa là chưa phân biệt được, không phải hai bên như nhau.
