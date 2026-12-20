# Phân tích độ nhạy RQ1 (dev, nhãn đã review)

Tạo bằng: python -m evaluation.compare_runs A.json B.json --split dev --exclude-review-flag ... (xem docstring). Chỉ để kiểm tra kết luận có đổi không khi bỏ các nhãn còn bị nghi ngờ; không phải kết quả chính.

## Tập A: --exclude-review-flag needs_recheck

### vi vs en-machine

Split: dev, 50 truy vấn (đã loại 10: v2-vi-009, v2-vi-018, v2-vi-034, v2-vi-042, v2-vi-044, v2-vi-046, v2-vi-050, v2-vi-058, v2-vi-071, v2-vi-073)

| Chỉ số | N | A: vi | B: en-machine | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 50 | 19 (38.0%) | 15 (30.0%) | 4 / 8 | 0.3877 |
| keyframe_hit@5 | 50 | 35 (70.0%) | 38 (76.0%) | 5 / 2 | 0.4531 |
| temporal_r@1_tiou0.5 | 50 | 8 (16.0%) | 8 (16.0%) | 4 / 4 | 1.0 |
| temporal_r@5_tiou0.5 | 50 | 10 (20.0%) | 11 (22.0%) | 6 / 5 | 1.0 |
| temporal_r@5_tiou0.3 | 50 | 36 (72.0%) | 31 (62.0%) | 6 / 11 | 0.3323 |

mIoU top 1: A 0.244 → B 0.271 (B−A = +0.027)

### vi vs en-reviewed

Split: dev, 50 truy vấn (đã loại 10: v2-vi-009, v2-vi-018, v2-vi-034, v2-vi-042, v2-vi-044, v2-vi-046, v2-vi-050, v2-vi-058, v2-vi-071, v2-vi-073)

| Chỉ số | N | A: vi | B: en-reviewed | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 50 | 19 (38.0%) | 18 (36.0%) | 5 / 6 | 1.0 |
| keyframe_hit@5 | 50 | 35 (70.0%) | 41 (82.0%) | 8 / 2 | 0.1094 |
| temporal_r@1_tiou0.5 | 50 | 8 (16.0%) | 9 (18.0%) | 4 / 3 | 1.0 |
| temporal_r@5_tiou0.5 | 50 | 10 (20.0%) | 12 (24.0%) | 6 / 4 | 0.7539 |
| temporal_r@5_tiou0.3 | 50 | 36 (72.0%) | 31 (62.0%) | 7 / 12 | 0.3593 |

mIoU top 1: A 0.244 → B 0.262 (B−A = +0.018)

### en-machine vs en-reviewed

Split: dev, 50 truy vấn (đã loại 10: v2-vi-009, v2-vi-018, v2-vi-034, v2-vi-042, v2-vi-044, v2-vi-046, v2-vi-050, v2-vi-058, v2-vi-071, v2-vi-073)

| Chỉ số | N | A: en-machine | B: en-reviewed | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 50 | 15 (30.0%) | 18 (36.0%) | 6 / 3 | 0.5078 |
| keyframe_hit@5 | 50 | 38 (76.0%) | 41 (82.0%) | 5 / 2 | 0.4531 |
| temporal_r@1_tiou0.5 | 50 | 8 (16.0%) | 9 (18.0%) | 3 / 2 | 1.0 |
| temporal_r@5_tiou0.5 | 50 | 11 (22.0%) | 12 (24.0%) | 4 / 3 | 1.0 |
| temporal_r@5_tiou0.3 | 50 | 31 (62.0%) | 31 (62.0%) | 6 / 6 | 1.0 |

mIoU top 1: A 0.271 → B 0.262 (B−A = -0.009)

### vi vs multilingual-vi

Split: dev, 50 truy vấn (đã loại 10: v2-vi-009, v2-vi-018, v2-vi-034, v2-vi-042, v2-vi-044, v2-vi-046, v2-vi-050, v2-vi-058, v2-vi-071, v2-vi-073)

| Chỉ số | N | A: vi | B: multilingual-vi | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 50 | 19 (38.0%) | 10 (20.0%) | 2 / 11 | 0.0225 |
| keyframe_hit@5 | 50 | 35 (70.0%) | 37 (74.0%) | 7 / 5 | 0.7744 |
| temporal_r@1_tiou0.5 | 50 | 8 (16.0%) | 6 (12.0%) | 5 / 7 | 0.7744 |
| temporal_r@5_tiou0.5 | 50 | 10 (20.0%) | 10 (20.0%) | 7 / 7 | 1.0 |
| temporal_r@5_tiou0.3 | 50 | 36 (72.0%) | 24 (48.0%) | 5 / 17 | 0.0169 |

mIoU top 1: A 0.244 → B 0.176 (B−A = -0.068)

## Tập B: --exclude-review-flag needs_recheck --exclude-review-flag not_human_reviewed_default_ok

### vi vs en-machine

Split: dev, 47 truy vấn (đã loại 13: v2-vi-009, v2-vi-018, v2-vi-034, v2-vi-042, v2-vi-044, v2-vi-046, v2-vi-047, v2-vi-048, v2-vi-050, v2-vi-054, v2-vi-058, v2-vi-071, v2-vi-073)

| Chỉ số | N | A: vi | B: en-machine | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 47 | 19 (40.4%) | 15 (31.9%) | 4 / 8 | 0.3877 |
| keyframe_hit@5 | 47 | 34 (72.3%) | 36 (76.6%) | 4 / 2 | 0.6875 |
| temporal_r@1_tiou0.5 | 47 | 8 (17.0%) | 8 (17.0%) | 4 / 4 | 1.0 |
| temporal_r@5_tiou0.5 | 47 | 10 (21.3%) | 11 (23.4%) | 6 / 5 | 1.0 |
| temporal_r@5_tiou0.3 | 47 | 35 (74.5%) | 29 (61.7%) | 4 / 10 | 0.1796 |

mIoU top 1: A 0.248 → B 0.277 (B−A = +0.029)

### vi vs en-reviewed

Split: dev, 47 truy vấn (đã loại 13: v2-vi-009, v2-vi-018, v2-vi-034, v2-vi-042, v2-vi-044, v2-vi-046, v2-vi-047, v2-vi-048, v2-vi-050, v2-vi-054, v2-vi-058, v2-vi-071, v2-vi-073)

| Chỉ số | N | A: vi | B: en-reviewed | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 47 | 19 (40.4%) | 17 (36.2%) | 4 / 6 | 0.7539 |
| keyframe_hit@5 | 47 | 34 (72.3%) | 38 (80.9%) | 6 / 2 | 0.2891 |
| temporal_r@1_tiou0.5 | 47 | 8 (17.0%) | 9 (19.1%) | 4 / 3 | 1.0 |
| temporal_r@5_tiou0.5 | 47 | 10 (21.3%) | 12 (25.5%) | 6 / 4 | 0.7539 |
| temporal_r@5_tiou0.3 | 47 | 35 (74.5%) | 29 (61.7%) | 5 / 11 | 0.2101 |

mIoU top 1: A 0.248 → B 0.274 (B−A = +0.026)

### en-machine vs en-reviewed

Split: dev, 47 truy vấn (đã loại 13: v2-vi-009, v2-vi-018, v2-vi-034, v2-vi-042, v2-vi-044, v2-vi-046, v2-vi-047, v2-vi-048, v2-vi-050, v2-vi-054, v2-vi-058, v2-vi-071, v2-vi-073)

| Chỉ số | N | A: en-machine | B: en-reviewed | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 47 | 15 (31.9%) | 17 (36.2%) | 5 / 3 | 0.7266 |
| keyframe_hit@5 | 47 | 36 (76.6%) | 38 (80.9%) | 4 / 2 | 0.6875 |
| temporal_r@1_tiou0.5 | 47 | 8 (17.0%) | 9 (19.1%) | 3 / 2 | 1.0 |
| temporal_r@5_tiou0.5 | 47 | 11 (23.4%) | 12 (25.5%) | 4 / 3 | 1.0 |
| temporal_r@5_tiou0.3 | 47 | 29 (61.7%) | 29 (61.7%) | 6 / 6 | 1.0 |

mIoU top 1: A 0.277 → B 0.274 (B−A = -0.003)

### vi vs multilingual-vi

Split: dev, 47 truy vấn (đã loại 13: v2-vi-009, v2-vi-018, v2-vi-034, v2-vi-042, v2-vi-044, v2-vi-046, v2-vi-047, v2-vi-048, v2-vi-050, v2-vi-054, v2-vi-058, v2-vi-071, v2-vi-073)

| Chỉ số | N | A: vi | B: multilingual-vi | chỉ B đúng / chỉ A đúng | p (McNemar) |
|---|---:|---:|---:|---:|---:|
| keyframe_hit@1 | 47 | 19 (40.4%) | 10 (21.3%) | 2 / 11 | 0.0225 |
| keyframe_hit@5 | 47 | 34 (72.3%) | 36 (76.6%) | 6 / 4 | 0.7539 |
| temporal_r@1_tiou0.5 | 47 | 8 (17.0%) | 6 (12.8%) | 5 / 7 | 0.7744 |
| temporal_r@5_tiou0.5 | 47 | 10 (21.3%) | 9 (19.1%) | 6 / 7 | 1.0 |
| temporal_r@5_tiou0.3 | 47 | 35 (74.5%) | 23 (48.9%) | 4 / 16 | 0.0118 |

mIoU top 1: A 0.248 → B 0.187 (B−A = -0.061)
