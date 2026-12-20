Split: dev, 50 truy vấn (đã loại 10: v2-vi-009, v2-vi-018, v2-vi-034, v2-vi-042, v2-vi-044, v2-vi-046, v2-vi-050, v2-vi-058, v2-vi-071, v2-vi-073)

| Chỉ số | N | A: vi | B: vi-nfd | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 50 | 19 (38.0%) | 5 (10.0%) | 2 / 16 | 0.0013 |
| keyframe_hit@5 | 50 | 35 (70.0%) | 31 (62.0%) | 8 / 12 | 0.5034 |
| temporal_r@1_tiou0.5 | 50 | 8 (16.0%) | 1 (2.0%) | 1 / 8 | 0.0391 |
| temporal_r@5_tiou0.5 | 50 | 10 (20.0%) | 7 (14.0%) | 6 / 9 | 0.6072 |
| temporal_r@5_tiou0.3 | 50 | 36 (72.0%) | 18 (36.0%) | 7 / 25 | 0.0021 |

mIoU top 1: A 0.244 → B 0.086 (B−A = -0.158)

p ≥ 0,05 nghĩa là chưa phân biệt được, không phải hai bên như nhau.
