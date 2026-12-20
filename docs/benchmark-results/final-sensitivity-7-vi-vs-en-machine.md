Split: test, 7 truy vấn (đã loại 2: v3-vi-002, v3-vi-005)

| Chỉ số | N | A: vi | B: en-machine | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 7 | 2 (28.6%) | 3 (42.9%) | 1 / 0 | 1.0 |
| keyframe_hit@5 | 7 | 5 (71.4%) | 5 (71.4%) | 1 / 1 | 1.0 |
| temporal_r@1_tiou0.5 | 7 | 1 (14.3%) | 2 (28.6%) | 1 / 0 | 1.0 |
| temporal_r@5_tiou0.5 | 7 | 3 (42.9%) | 2 (28.6%) | 0 / 1 | 1.0 |
| temporal_r@5_tiou0.3 | 7 | 4 (57.1%) | 3 (42.9%) | 1 / 2 | 1.0 |

mIoU top 1: A 0.198 → B 0.270 (B−A = +0.071)

p ≥ 0,05 nghĩa là chưa phân biệt được, không phải hai bên như nhau.
