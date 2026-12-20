Split: dev, 50 truy vấn (đã loại 10: v2-vi-009, v2-vi-018, v2-vi-034, v2-vi-042, v2-vi-044, v2-vi-046, v2-vi-050, v2-vi-058, v2-vi-071, v2-vi-073)

| Chỉ số | N | A: vi | B: vi-nodiac | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 50 | 19 (38.0%) | 12 (24.0%) | 5 / 12 | 0.1435 |
| keyframe_hit@5 | 50 | 35 (70.0%) | 35 (70.0%) | 9 / 9 | 1.0 |
| temporal_r@1_tiou0.5 | 50 | 8 (16.0%) | 12 (24.0%) | 8 / 4 | 0.3877 |
| temporal_r@5_tiou0.5 | 50 | 10 (20.0%) | 18 (36.0%) | 11 / 3 | 0.0574 |
| temporal_r@5_tiou0.3 | 50 | 36 (72.0%) | 29 (58.0%) | 5 / 12 | 0.1435 |

mIoU top 1: A 0.244 → B 0.222 (B−A = -0.022)

p ≥ 0,05 nghĩa là chưa phân biệt được, không phải hai bên như nhau.
