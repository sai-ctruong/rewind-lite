# Kết quả `test` cuối và nhật ký

Áp dụng đúng [test-run-plan.md](test-run-plan.md) (đã chốt ngày 2026-12-20, 22:32, và không được sửa). **Đây là số mô tả trên 9 truy vấn đã từng bị xem ở bản nhãn trước review, không phải bằng chứng kiểm tra độc lập** (mục 1 của kế hoạch). Không có p-value nào được diễn giải: với 9 truy vấn không phép thử nào đạt được ngưỡng ý nghĩa.

## 1. Nhật ký

| Thời điểm (2026-12-20) | Sự kiện |
|---|---|
| 22:32 | Chốt: `data/annotations/test_freeze.json` (checksum nhãn `27209185…`, 68 file mã, 9 truy vấn `test`, 4 điều kiện) và đóng gói |
| trước 22:46 | Một lượt chạy trên Kaggle (Tesla T4, GPU, `--split all`, 4 điều kiện); `final-test-results.zip` có dấu thời gian 22:46 |
| 22:48 | `record`: xác minh khớp bản chốt và khóa (`status: RUN_RECORDED`) |

- **Chạy một lần; không chạy lại.** Không có lỗi hạ tầng, không dừng ở bước kiểm tra chốt, không sửa mã hay nhãn sau khi chốt.
- **Không có sai lệch so với kế hoạch.** Cả bốn điều kiện chạy đủ; báo cáo gồm đúng 9 truy vấn `test`; `config.excluded_query_ids` rỗng.
- Tôi (Claude) đã mở bảng dev và kiểm tra provenance **trước** khi mở số `test`, đúng thứ tự kế hoạch quy định. Trước đó chỉ đọc danh sách file trong gói và đếm dòng lỗi trong log (log có chứa tóm tắt số `test` nên không in nội dung).

## 2. Kiểm tra trước khi đọc số test

- Cả bốn báo cáo: `status = MEASURED_INTERNAL_LABELS`, `split = all`, `device = cuda`, đúng model và revision, đúng nguồn truy vấn, checksum nhãn, nhãn vắng mặt và manifest **trùng** file chốt, 69 truy vấn có đáp án (60 dev + 9 test) và 11 vắng mặt (dev), khoảng cách keyframe 5 giây, không giới hạn đỉnh temporal. Bản sao `test_freeze.json` trong kết quả **trùng từng byte** với bản trong repo.
- Môi trường (Tesla T4, Python 3.13.16, torch 2.11.0+cu130, transformers 4.57.3) **giống** các lượt RQ1 và RQ3 ([final-environment.json](benchmark-results/final-environment.json)). Log của cả 8 lệnh không có dòng lỗi hay cảnh báo.
- **Tái lập dev so với RQ1: 0 truy vấn lệch trên 60, ở cả bốn điều kiện** (so từng truy vấn các kết quả Hit@1, Hit@5, R@5 tIoU 0,3 và R@1 tIoU 0,5). Số dev: Việt 24/45/11/14/42 và mIoU 0,260; dịch máy 21/48/10/14/37 và 0,271; dịch có sửa 22/51/11/15/35 và 0,263; đa ngữ 15/46/8/13/29 và 0,193; đúng bằng RQ1. Môi trường chạy đúng như các lần trước.

## 3. Kết quả trên 9 truy vấn `test` (báo cáo chính)

Số truy vấn đúng trên 9, khoảng tin cậy Wilson 95% trong ngoặc vuông (đơn vị %):

| Điều kiện | Hit@1 | Hit@5 | R@1, tIoU≥0,5 | R@5, tIoU≥0,5 | R@5, tIoU≥0,3 | mIoU top 1 |
|---|---:|---:|---:|---:|---:|---:|
| **Việt trực tiếp, SigLIP2 (chính)** | 3/9 [12–65] | 6/9 [35–88] | 2/9 [6–55] | 4/9 [19–73] | 5/9 [27–81] | 0,252 |
| Dịch máy → SigLIP2 | 4/9 [19–73] | 7/9 [45–94] | 3/9 [12–65] | 3/9 [12–65] | 5/9 [27–81] | 0,315 |
| Dịch có sửa (AI nháp) → SigLIP2 | 4/9 [19–73] | 7/9 [45–94] | 3/9 [12–65] | 4/9 [19–73] | 6/9 [35–88] | 0,272 |
| Việt trực tiếp, SigLIP đa ngữ | 2/9 [6–55] | 5/9 [27–81] | 1/9 [2–44] | 5/9 [27–81] | 5/9 [27–81] | 0,119 |

Cả 9 truy vấn đều có frame đúng được lấy mẫu và giữ trong index (`coverage = covered` ở điều kiện chính), nên không có truy vấn nào hỏng vì thiếu dữ liệu đầu vào.

**Số truy vấn bất đồng hai chiều** giữa hai điều kiện (chỉ B đúng / chỉ A đúng), 9 truy vấn:

| A so với B | Hit@1 | Hit@5 | R@1 (0,5) | R@5 (0,5) | R@5 (0,3) |
|---|---:|---:|---:|---:|---:|
| Việt vs dịch máy | 1 / 0 | 2 / 1 | 1 / 0 | 0 / 1 | 2 / 2 |
| Việt vs dịch có sửa | 1 / 0 | 2 / 1 | 1 / 0 | 0 / 0 | 2 / 1 |
| dịch máy vs dịch có sửa | 1 / 1 | 1 / 1 | 0 / 0 | 1 / 0 | 1 / 0 |
| Việt vs đa ngữ | 1 / 2 | 0 / 1 | 0 / 1 | 1 / 0 | 1 / 1 |

Ở các chỉ số đếm, chênh **ròng** giữa hai điều kiện bất kỳ chỉ là **0 hoặc 1 truy vấn** (số bất đồng mỗi chiều tối đa 2). Báo cáo gốc và bảng so sánh có p-value: [final-vi](benchmark-results/final-vi.json), [final-en-machine](benchmark-results/final-en-machine.json), [final-en-reviewed](benchmark-results/final-en-reviewed.json), [final-multilingual-vi](benchmark-results/final-multilingual-vi.json) và `final-compare-*.{json,md}` cùng thư mục. Không dùng p-value đó.

## 4. Độ nhạy đã đặt trước: bỏ hai nhãn còn nghi ngờ (còn 7 truy vấn)

Bỏ v3-vi-002 và v3-vi-005 (`needs_recheck` từ lượt review 2026-12-19, chốt trước mọi số test). Bảng: [final-sensitivity-7-*](benchmark-results/).

| Điều kiện | Hit@1 | Hit@5 | R@1 (0,5) | R@5 (0,5) | R@5 (0,3) | mIoU |
|---|---:|---:|---:|---:|---:|---:|
| Việt trực tiếp | 2/7 [8–64] | 5/7 [36–92] | 1/7 [3–51] | 3/7 [16–75] | 4/7 [25–84] | 0,198 |
| Dịch máy | 3/7 [16–75] | 5/7 [36–92] | 2/7 [8–64] | 2/7 [8–64] | 3/7 [16–75] | 0,270 |
| Dịch có sửa | 3/7 [16–75] | 6/7 [49–97] | 2/7 [8–64] | 3/7 [16–75] | 4/7 [25–84] | 0,277 |
| Đa ngữ | 1/7 [3–51] | 4/7 [25–84] | 0/7 [0–35] | 4/7 [25–84] | 4/7 [25–84] | 0,063 |

Hai bảng **không đổi hướng chính**: đa ngữ vẫn thấp nhất, điều kiện chính vẫn thấp hơn hai điều kiện dịch ở mIoU và Hit@1; chỉ thứ tự giữa dịch máy và dịch có sửa ở mIoU đổi chỗ (0,315 và 0,272 thành 0,270 và 0,277). Số tuyệt đối của điều kiện chính thấp hơn rõ ở mIoU (0,252 → 0,198) vì v3-vi-002 là một trong hai truy vấn cho kết quả tốt nhất (tIoU 0,885), nên bỏ nó kéo mIoU xuống. Nghĩa là mIoU của điều kiện chính phụ thuộc mạnh vào một hai truy vấn.

## 5. Đối chiếu hướng với `dev` (bằng lời, không kiểm định)

- **Điều kiện chính:** Hit@1 33% (3/9) và Hit@5 67% (6/9) trên test so với 40% và 75% trên dev; R@5 tIoU≥0,3 56% so với 70%; mIoU 0,252 so với 0,260. Cùng mức, thấp hơn nhẹ ở các chỉ số keyframe, và nằm trọn trong khoảng tin cậy rộng của test. Không kết luận được test "thấp hơn" hay "giống" dev.
- **Dịch so với Việt trực tiếp:** trên dev chưa phân biệt được; trên test hai điều kiện dịch cao hơn điều kiện chính đúng 1 truy vấn ở Hit@1 và ở Hit@5; ở R@5 (0,5) dịch máy thấp hơn 1 và dịch có sửa bằng; ở R@5 (0,3) dịch máy bằng và dịch có sửa cao hơn 1. Cùng kết luận: chưa phân biệt được, hướng không nhất quán.
- **Dịch có sửa so với dịch máy:** trên dev và test đều không phân biệt được (chênh ròng tối đa 1 truy vấn ở các chỉ số đếm).
- **Encoder đa ngữ:** thấp nhất ở Hit@1, Hit@5, R@1 và mIoU, giống hướng ở dev. Nhưng cao nhất ở R@5 tIoU≥0,5 (5/9 so với 4/9) và bằng ở R@5 tIoU≥0,3. Chênh ròng tối đa 1 truy vấn ở các chỉ số đếm (mIoU thấp hơn nhiều, nhưng mIoU phụ thuộc vào vài truy vấn, xem mục 6), nên chỉ nói được là "không mâu thuẫn với hướng ở dev".

## 6. Điều đáng ghi thêm khi bị hỏi

- **Test này không mù, và có bằng chứng cụ thể:** v3-vi-003 có top 1 tIoU **0,865** trong lượt này, đúng bằng con số tài liệu [corpus-v3-temporal-evaluation.md](corpus-v3-temporal-evaluation.md) ghi cho lượt đo ngày 2026-11-19. Nhãn của truy vấn này không đổi qua lượt review nên dự đoán không đổi, tức đây chính là một dự đoán đã được xem từ trước.
- **Hai truy vấn chiếm khoảng 77% tổng IoU của điều kiện chính** (v3-vi-002: 0,885; v3-vi-003: 0,865; tổng 1,75 trên 2,27); bảy truy vấn còn lại cộng lại chỉ 0,52. Vì vậy mIoU trên 9 truy vấn là con số rất mong manh.
- **Điều kiện chính không phải là điều kiện tốt nhất trên test** (hai điều kiện dịch cao hơn ở mIoU, 0,315 và 0,272 so với 0,252, và cao hơn 1 truy vấn ở Hit@1 và Hit@5). Kết quả này đã được báo cáo nguyên vẹn, không lọc; chênh lệch chỉ 1 đến 2 truy vấn nên không đủ để đổi kết luận nào của RQ1.
- **Không có phép đo nào về truy vấn vắng mặt trên test** (0 truy vấn vắng mặt), nên không có độ đặc hiệu ở đây.

## 7. Cách viết trong báo cáo

Được viết: "trên 9 truy vấn `test` (5 video, 3 người, đã từng được xem ở bản nhãn trước review), điều kiện chính đạt Hit@1 3/9 (khoảng tin cậy 12–65%), Hit@5 6/9 (35–88%) và mIoU 0,252; số này tương đương trên dev trong phạm vi sai số rất rộng và không đủ để phân biệt các điều kiện."

Không được viết: "kiểm tra độc lập", "xác nhận RQ1", "không bị overfit", "dịch tốt hơn" hay "đa ngữ kém hơn" dựa trên test.

## 8. Tệp liên quan

`docs/benchmark-results/final-*.json` (4 báo cáo gốc, 4 bảng so sánh, 4 bảng độ nhạy 7 truy vấn, môi trường) và `final-*.md` (bảng dạng đọc). Kế hoạch: [test-run-plan.md](test-run-plan.md). Bản chốt và ghi nhận: `data/annotations/test_freeze.json`.
