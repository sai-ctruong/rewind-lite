Split: dev. Nhóm chồng lấn (một truy vấn có thể thuộc nhiều loại). Mỗi ô là số truy vấn đúng / N (tỉ lệ).

### Hit@1

| Loại | N | vi | en-machine | en-reviewed | multilingual-vi |
|---|---:|---:|---:|---:|---:|
| (tất cả) | 60 | 24/60 (40%) | 21/60 (35%) | 22/60 (37%) | 15/60 (25%) |
| temporal_cue | 8 | 4/8 (50%) | 3/8 (38%) | 2/8 (25%) | 1/8 (12%) |
| spatial_relation | 22 | 8/22 (36%) | 9/22 (41%) | 9/22 (41%) | 6/22 (27%) |
| multi_entity | 25 | 9/25 (36%) | 11/25 (44%) | 9/25 (36%) | 5/25 (20%) |
| (không loại nào) | 26 | 11/26 (42%) | 8/26 (31%) | 11/26 (42%) | 8/26 (31%) |

### Hit@5

| Loại | N | vi | en-machine | en-reviewed | multilingual-vi |
|---|---:|---:|---:|---:|---:|
| (tất cả) | 60 | 45/60 (75%) | 48/60 (80%) | 51/60 (85%) | 46/60 (77%) |
| temporal_cue | 8 | 6/8 (75%) | 7/8 (88%) | 7/8 (88%) | 7/8 (88%) |
| spatial_relation | 22 | 17/22 (77%) | 18/22 (82%) | 21/22 (95%) | 17/22 (77%) |
| multi_entity | 25 | 18/25 (72%) | 20/25 (80%) | 22/25 (88%) | 18/25 (72%) |
| (không loại nào) | 26 | 20/26 (77%) | 20/26 (77%) | 21/26 (81%) | 20/26 (77%) |

### R@1 tIoU≥0,5

| Loại | N | vi | en-machine | en-reviewed | multilingual-vi |
|---|---:|---:|---:|---:|---:|
| (tất cả) | 60 | 11/60 (18%) | 10/60 (17%) | 11/60 (18%) | 8/60 (13%) |
| temporal_cue | 8 | 1/8 (12%) | 0/8 (0%) | 0/8 (0%) | 1/8 (12%) |
| spatial_relation | 22 | 6/22 (27%) | 5/22 (23%) | 6/22 (27%) | 3/22 (14%) |
| multi_entity | 25 | 7/25 (28%) | 5/25 (20%) | 6/25 (24%) | 2/25 (8%) |
| (không loại nào) | 26 | 3/26 (12%) | 4/26 (15%) | 4/26 (15%) | 4/26 (15%) |

### R@5 tIoU≥0,5

| Loại | N | vi | en-machine | en-reviewed | multilingual-vi |
|---|---:|---:|---:|---:|---:|
| (tất cả) | 60 | 14/60 (23%) | 14/60 (23%) | 15/60 (25%) | 13/60 (22%) |
| temporal_cue | 8 | 1/8 (12%) | 0/8 (0%) | 0/8 (0%) | 1/8 (12%) |
| spatial_relation | 22 | 7/22 (32%) | 7/22 (32%) | 8/22 (36%) | 3/22 (14%) |
| multi_entity | 25 | 8/25 (32%) | 7/25 (28%) | 8/25 (32%) | 3/25 (12%) |
| (không loại nào) | 26 | 5/26 (19%) | 6/26 (23%) | 6/26 (23%) | 8/26 (31%) |

### R@5 tIoU≥0,3

| Loại | N | vi | en-machine | en-reviewed | multilingual-vi |
|---|---:|---:|---:|---:|---:|
| (tất cả) | 60 | 42/60 (70%) | 37/60 (62%) | 35/60 (58%) | 29/60 (48%) |
| temporal_cue | 8 | 4/8 (50%) | 2/8 (25%) | 4/8 (50%) | 3/8 (38%) |
| spatial_relation | 22 | 18/22 (82%) | 16/22 (73%) | 16/22 (73%) | 8/22 (36%) |
| multi_entity | 25 | 20/25 (80%) | 17/25 (68%) | 16/25 (64%) | 10/25 (40%) |
| (không loại nào) | 26 | 17/26 (65%) | 16/26 (62%) | 13/26 (50%) | 15/26 (58%) |

### mIoU top 1

| Loại | N | vi | en-machine | en-reviewed | multilingual-vi |
|---|---:|---:|---:|---:|---:|
| (tất cả) | 60 | 0.260 | 0.271 | 0.263 | 0.193 |
| temporal_cue | 8 | 0.160 | 0.160 | 0.156 | 0.183 |
| spatial_relation | 22 | 0.327 | 0.297 | 0.319 | 0.196 |
| multi_entity | 25 | 0.308 | 0.294 | 0.277 | 0.154 |
| (không loại nào) | 26 | 0.246 | 0.265 | 0.262 | 0.223 |

### Khoảng tin cậy Wilson 95% của điều kiện `vi`

| Loại | N | Hit@5 | R@5 tIoU≥0,3 | R@1 tIoU≥0,5 |
|---|---:|---:|---:|---:|
| (tất cả) | 60 | 75% [63–84] | 70% [57–80] | 18% [11–30] |
| temporal_cue | 8 | 75% [41–93] | 50% [22–78] | 12% [2–47] |
| spatial_relation | 22 | 77% [57–90] | 82% [61–93] | 27% [13–48] |
| multi_entity | 25 | 72% [52–86] | 80% [61–91] | 28% [14–48] |
| (không loại nào) | 26 | 77% [58–89] | 65% [46–81] | 12% [4–29] |

### Độ dài cửa sổ đáp án theo loại (trung vị, giây)

| Loại | N | Trung vị |
|---|---:|---:|
| (tất cả) | 60 | 5.0 |
| temporal_cue | 8 | 4.5 |
| spatial_relation | 22 | 9.5 |
| multi_entity | 25 | 6.0 |
| (không loại nào) | 26 | 5.0 |

### Kết quả của `vi` theo độ dài cửa sổ đáp án (tIoU dễ đạt hơn với cửa sổ dài)

| Độ dài cửa sổ | N | Hit@5 | R@5 tIoU≥0,3 | R@1 tIoU≥0,5 |
|---|---:|---:|---:|---:|
| dưới 5 s | 24 | 15/24 | 13/24 | 2/24 |
| 5 đến dưới 10 s | 17 | 13/17 | 11/17 | 1/17 |
| từ 10 s | 19 | 17/19 | 18/19 | 8/19 |

### Truy vấn sai của điều kiện `vi`

- **(tất cả)**: Hit@5 sai 15: v2-vi-005, v2-vi-006, v2-vi-008, v2-vi-022, v2-vi-035, v2-vi-036, v2-vi-047, v2-vi-051, v2-vi-052, v2-vi-053, v2-vi-054, v2-vi-059, v2-vi-060, v2-vi-069, v2-vi-078
  R@5 tIoU≥0,3 sai 18: v2-vi-006, v2-vi-021, v2-vi-022, v2-vi-034, v2-vi-035, v2-vi-036, v2-vi-041, v2-vi-042, v2-vi-047, v2-vi-051, v2-vi-052, v2-vi-054, v2-vi-069, v2-vi-071, v2-vi-073, v2-vi-074, v2-vi-079, v2-vi-082
- **temporal_cue**: Hit@5 sai 2: v2-vi-022, v2-vi-052
  R@5 tIoU≥0,3 sai 4: v2-vi-022, v2-vi-052, v2-vi-071, v2-vi-082
- **spatial_relation**: Hit@5 sai 5: v2-vi-035, v2-vi-036, v2-vi-054, v2-vi-059, v2-vi-060
  R@5 tIoU≥0,3 sai 4: v2-vi-035, v2-vi-036, v2-vi-042, v2-vi-054
- **multi_entity**: Hit@5 sai 7: v2-vi-035, v2-vi-036, v2-vi-047, v2-vi-054, v2-vi-059, v2-vi-060, v2-vi-078
  R@5 tIoU≥0,3 sai 5: v2-vi-035, v2-vi-036, v2-vi-042, v2-vi-047, v2-vi-054
- **(không loại nào)**: Hit@5 sai 6: v2-vi-005, v2-vi-006, v2-vi-008, v2-vi-051, v2-vi-053, v2-vi-069
  R@5 tIoU≥0,3 sai 9: v2-vi-006, v2-vi-021, v2-vi-034, v2-vi-041, v2-vi-051, v2-vi-069, v2-vi-073, v2-vi-074, v2-vi-079

Chỉ là mô tả: nhóm nhỏ, chồng lấn, và các truy vấn cùng video có tương quan; khoảng tin cậy rộng chồng nhau không cho phép kết luận loại nào khó hơn.
