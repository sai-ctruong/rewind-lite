Split: test, 9 truy vấn

| Chỉ số | N | A: vi | B: en-machine | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 9 | 3 (33.3%) | 4 (44.4%) | 1 / 0 | 1.0 |
| keyframe_hit@5 | 9 | 6 (66.7%) | 7 (77.8%) | 2 / 1 | 1.0 |
| temporal_r@1_tiou0.5 | 9 | 2 (22.2%) | 3 (33.3%) | 1 / 0 | 1.0 |
| temporal_r@5_tiou0.5 | 9 | 4 (44.4%) | 3 (33.3%) | 0 / 1 | 1.0 |
| temporal_r@5_tiou0.3 | 9 | 5 (55.6%) | 5 (55.6%) | 2 / 2 | 1.0 |

mIoU top 1: A 0.252 → B 0.315 (B−A = +0.062)

p ≥ 0,05 nghĩa là chưa phân biệt được, không phải hai bên như nhau.
