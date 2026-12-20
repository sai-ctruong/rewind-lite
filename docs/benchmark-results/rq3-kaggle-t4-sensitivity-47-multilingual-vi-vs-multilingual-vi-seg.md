Split: dev, 47 truy vấn (đã loại 13: v2-vi-009, v2-vi-018, v2-vi-034, v2-vi-042, v2-vi-044, v2-vi-046, v2-vi-047, v2-vi-048, v2-vi-050, v2-vi-054, v2-vi-058, v2-vi-071, v2-vi-073)

| Chỉ số | N | A: multilingual-vi | B: multilingual-vi-seg | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 47 | 10 (21.3%) | 7 (14.9%) | 1 / 4 | 0.375 |
| keyframe_hit@5 | 47 | 36 (76.6%) | 37 (78.7%) | 2 / 1 | 1.0 |
| temporal_r@1_tiou0.5 | 47 | 6 (12.8%) | 6 (12.8%) | 4 / 4 | 1.0 |
| temporal_r@5_tiou0.5 | 47 | 9 (19.1%) | 17 (36.2%) | 13 / 5 | 0.0963 |
| temporal_r@5_tiou0.3 | 47 | 23 (48.9%) | 27 (57.4%) | 10 / 6 | 0.4545 |

mIoU top 1: A 0.187 → B 0.155 (B−A = -0.032)

p ≥ 0,05 nghĩa là chưa phân biệt được, không phải hai bên như nhau.
