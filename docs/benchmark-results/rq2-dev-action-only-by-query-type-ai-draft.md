> Trạng thái loại truy vấn: **ai_draft_unverified** (chưa được người xác nhận hoàn toàn).

Split: dev, chỉ category `action`. Nhóm chồng lấn (một truy vấn có thể thuộc nhiều loại). Mỗi ô là số truy vấn đúng / N (tỉ lệ).

### Hit@1

| Loại | N | vi | en-machine | en-reviewed | multilingual-vi |
|---|---:|---:|---:|---:|---:|
| (tất cả) | 36 | 14/36 (39%) | 12/36 (33%) | 13/36 (36%) | 10/36 (28%) |
| temporal_cue | 5 | 3/5 (60%) | 3/5 (60%) | 2/5 (40%) | 1/5 (20%) |
| spatial_relation | 5 | 1/5 (20%) | 2/5 (40%) | 2/5 (40%) | 1/5 (20%) |
| multi_entity | 8 | 3/8 (38%) | 4/8 (50%) | 2/8 (25%) | 1/8 (12%) |
| (không loại nào) | 24 | 9/24 (38%) | 6/24 (25%) | 9/24 (38%) | 8/24 (33%) |

### Hit@5

| Loại | N | vi | en-machine | en-reviewed | multilingual-vi |
|---|---:|---:|---:|---:|---:|
| (tất cả) | 36 | 27/36 (75%) | 29/36 (81%) | 29/36 (81%) | 26/36 (72%) |
| temporal_cue | 5 | 4/5 (80%) | 4/5 (80%) | 4/5 (80%) | 4/5 (80%) |
| spatial_relation | 5 | 4/5 (80%) | 5/5 (100%) | 5/5 (100%) | 4/5 (80%) |
| multi_entity | 8 | 7/8 (88%) | 8/8 (100%) | 7/8 (88%) | 6/8 (75%) |
| (không loại nào) | 24 | 17/24 (71%) | 18/24 (75%) | 19/24 (79%) | 17/24 (71%) |

### R@1 tIoU≥0,5

| Loại | N | vi | en-machine | en-reviewed | multilingual-vi |
|---|---:|---:|---:|---:|---:|
| (tất cả) | 36 | 5/36 (14%) | 4/36 (11%) | 6/36 (17%) | 4/36 (11%) |
| temporal_cue | 5 | 1/5 (20%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) |
| spatial_relation | 5 | 0/5 (0%) | 0/5 (0%) | 1/5 (20%) | 0/5 (0%) |
| multi_entity | 8 | 2/8 (25%) | 1/8 (12%) | 2/8 (25%) | 0/8 (0%) |
| (không loại nào) | 24 | 3/24 (12%) | 3/24 (12%) | 4/24 (17%) | 4/24 (17%) |

### R@5 tIoU≥0,5

| Loại | N | vi | en-machine | en-reviewed | multilingual-vi |
|---|---:|---:|---:|---:|---:|
| (tất cả) | 36 | 8/36 (22%) | 6/36 (17%) | 8/36 (22%) | 9/36 (25%) |
| temporal_cue | 5 | 1/5 (20%) | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) |
| spatial_relation | 5 | 1/5 (20%) | 0/5 (0%) | 1/5 (20%) | 0/5 (0%) |
| multi_entity | 8 | 3/8 (38%) | 1/8 (12%) | 2/8 (25%) | 0/8 (0%) |
| (không loại nào) | 24 | 5/24 (21%) | 5/24 (21%) | 6/24 (25%) | 9/24 (38%) |

### R@5 tIoU≥0,3

| Loại | N | vi | en-machine | en-reviewed | multilingual-vi |
|---|---:|---:|---:|---:|---:|
| (tất cả) | 36 | 24/36 (67%) | 23/36 (64%) | 19/36 (53%) | 19/36 (53%) |
| temporal_cue | 5 | 2/5 (40%) | 1/5 (20%) | 2/5 (40%) | 1/5 (20%) |
| spatial_relation | 5 | 5/5 (100%) | 4/5 (80%) | 3/5 (60%) | 2/5 (40%) |
| multi_entity | 8 | 8/8 (100%) | 6/8 (75%) | 4/8 (50%) | 4/8 (50%) |
| (không loại nào) | 24 | 15/24 (62%) | 16/24 (67%) | 13/24 (54%) | 14/24 (58%) |

### mIoU top 1

| Loại | N | vi | en-machine | en-reviewed | multilingual-vi |
|---|---:|---:|---:|---:|---:|
| (tất cả) | 36 | 0.230 | 0.280 | 0.258 | 0.189 |
| temporal_cue | 5 | 0.256 | 0.225 | 0.179 | 0.122 |
| spatial_relation | 5 | 0.157 | 0.265 | 0.328 | 0.192 |
| multi_entity | 8 | 0.287 | 0.359 | 0.314 | 0.148 |
| (không loại nào) | 24 | 0.228 | 0.265 | 0.254 | 0.218 |

### Khoảng tin cậy Wilson 95% của điều kiện `vi`

| Loại | N | Hit@5 | R@5 tIoU≥0,3 | R@1 tIoU≥0,5 |
|---|---:|---:|---:|---:|
| (tất cả) | 36 | 75% [59–86] | 67% [50–80] | 14% [6–29] |
| temporal_cue | 5 | 80% [38–96] | 40% [12–77] | 20% [4–62] |
| spatial_relation | 5 | 80% [38–96] | 100% [57–100] | 0% [0–43] |
| multi_entity | 8 | 88% [53–98] | 100% [68–100] | 25% [7–59] |
| (không loại nào) | 24 | 71% [51–85] | 62% [43–79] | 12% [4–31] |

### Độ dài cửa sổ đáp án theo loại (trung vị, giây)

| Loại | N | Trung vị |
|---|---:|---:|
| (tất cả) | 36 | 5.0 |
| temporal_cue | 5 | 5.0 |
| spatial_relation | 5 | 5.0 |
| multi_entity | 8 | 5.0 |
| (không loại nào) | 24 | 4.5 |

### Kết quả của `vi` theo độ dài cửa sổ đáp án (tIoU dễ đạt hơn với cửa sổ dài)

| Độ dài cửa sổ | N | Hit@5 | R@5 tIoU≥0,3 | R@1 tIoU≥0,5 |
|---|---:|---:|---:|---:|
| dưới 5 s | 17 | 11/17 | 9/17 | 2/17 |
| 5 đến dưới 10 s | 13 | 10/13 | 9/13 | 1/13 |
| từ 10 s | 6 | 6/6 | 6/6 | 2/6 |

### Truy vấn sai của điều kiện `vi`

- **(tất cả)**: Hit@5 sai 9: v2-vi-005, v2-vi-006, v2-vi-022, v2-vi-047, v2-vi-051, v2-vi-053, v2-vi-060, v2-vi-069, v2-vi-078
  R@5 tIoU≥0,3 sai 12: v2-vi-006, v2-vi-021, v2-vi-022, v2-vi-041, v2-vi-047, v2-vi-051, v2-vi-069, v2-vi-071, v2-vi-073, v2-vi-074, v2-vi-079, v2-vi-082
- **temporal_cue**: Hit@5 sai 1: v2-vi-022
  R@5 tIoU≥0,3 sai 3: v2-vi-022, v2-vi-071, v2-vi-082
- **spatial_relation**: Hit@5 sai 1: v2-vi-060
  R@5 tIoU≥0,3 sai 0: –
- **multi_entity**: Hit@5 sai 1: v2-vi-060
  R@5 tIoU≥0,3 sai 0: –
- **(không loại nào)**: Hit@5 sai 7: v2-vi-005, v2-vi-006, v2-vi-047, v2-vi-051, v2-vi-053, v2-vi-069, v2-vi-078
  R@5 tIoU≥0,3 sai 9: v2-vi-006, v2-vi-021, v2-vi-041, v2-vi-047, v2-vi-051, v2-vi-069, v2-vi-073, v2-vi-074, v2-vi-079

Chỉ là mô tả: nhóm nhỏ, chồng lấn, và các truy vấn cùng video có tương quan; khoảng tin cậy rộng chồng nhau không cho phép kết luận loại nào khó hơn.
