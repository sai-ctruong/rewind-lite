Split: dev, 50 truy vấn (đã loại 10: v2-vi-009, v2-vi-018, v2-vi-034, v2-vi-042, v2-vi-044, v2-vi-046, v2-vi-050, v2-vi-058, v2-vi-071, v2-vi-073)

| Chỉ số | N | A: vi | B: vi-seg | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 50 | 19 (38.0%) | 10 (20.0%) | 0 / 9 | 0.0039 |
| keyframe_hit@5 | 50 | 35 (70.0%) | 35 (70.0%) | 5 / 5 | 1.0 |
| temporal_r@1_tiou0.5 | 50 | 8 (16.0%) | 4 (8.0%) | 4 / 8 | 0.3877 |
| temporal_r@5_tiou0.5 | 50 | 10 (20.0%) | 12 (24.0%) | 6 / 4 | 0.7539 |
| temporal_r@5_tiou0.3 | 50 | 36 (72.0%) | 32 (64.0%) | 2 / 6 | 0.2891 |

mIoU top 1: A 0.244 → B 0.168 (B−A = -0.076)

p ≥ 0,05 nghĩa là chưa phân biệt được, không phải hai bên như nhau.
