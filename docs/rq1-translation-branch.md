# RQ1: dịch Việt→Anh so với mã hóa tiếng Việt trực tiếp

> **Trạng thái 2026-12-19:** bảng chính bên dưới đã chạy lại trên **nhãn đã được một thành viên review** (`corpus_v3_labels_single_review.json`: dev có 60 truy vấn có đáp án + 11 truy vấn vắng mặt). Bảng của lần chạy trước (nhãn chưa review, 64 truy vấn) được giữ ở mục "Kết quả lần chạy trước" **chỉ để đối chiếu**, không trích làm kết quả.
> Phương pháp review là "một người xem lại", không phải review kép độc lập nên không có kappa giữa người với người. Theo lời người review (xác nhận 2026-12-20, không có cách kiểm chứng ngoài lời khai), người review **không mở** `verify_MinhHuy.csv` và `ai_prereview.*` trước hoặc trong lúc review; người review vẫn thấy nhãn gốc do Codex soạn vì đó là đối tượng cần review.
> **Lưu ý checksum:** các báo cáo Kaggle `rq1-kaggle-t4-reviewed-*` (19/12) ghi checksum file nhãn cũ `a6d8d504…`. Sau đó (20/12) chỉ trường `review_method` của file nhãn được cập nhật để ghi lời khai trên (đã đối chiếu: không có truy vấn, cửa sổ thời gian hay phân chia nào thay đổi), nên checksum hiện tại là `27209185…`. Nội dung nhãn dùng để chấm giống hệt, nhưng không thể so sánh báo cáo cũ với báo cáo mới bằng `compare_runs` (công cụ từ chối vì checksum khác); mọi điều kiện của các lần chạy sau (RQ3) được chạy lại cùng một lượt trên file nhãn mới. Còn 10 nhãn dev bị đánh dấu `needs_recheck` và 3 nhãn dev chưa được người xem (xem phân tích độ nhạy). Bản dịch en_reviewed (kể cả 17 câu mới) vẫn là bản nháp của AI.

RQ1 hỏi: với truy vấn tiếng Việt, dịch sang tiếng Anh rồi đưa vào mô hình, hay mã hóa trực tiếp, hướng nào định vị tốt hơn? Tài liệu này mô tả nhánh dịch đã cài đặt, cách chạy lại, và kết quả đo trên `dev`. **Mọi kết quả ở đây chỉ trên `dev` (60 truy vấn có đáp án + 11 truy vấn vắng mặt). Nhãn gốc do AI (Codex) soạn rồi một thành viên xem lại; bản dịch có sửa do AI soạn, chưa có người xác nhận; chưa chạm `test`. Đây là bằng chứng sơ bộ, chưa phải kết luận cuối.**

## Thiết kế

Cả hai điều kiện dùng **cùng một index video** (SigLIP2, lấy mẫu 0,5 giây, tối đa 512 frame), cùng nhãn, cùng thuật toán tìm kiếm và cùng cách chấm. Chỉ khác chuỗi văn bản đưa vào bộ mã hóa text.

| Điều kiện | Văn bản đưa vào encoder | Trạng thái |
|---|---|---|
| Việt trực tiếp (SigLIP2) | Câu tiếng Việt gốc | Đã đo (`dev`, GPU T4 và CPU) |
| Việt→Anh (dịch máy) | Bản dịch của `Helsinki-NLP/opus-mt-vi-en` | Đã đo (`dev`, GPU T4 và CPU) |
| Việt→Anh (dịch có sửa) | Bản dịch máy đã được sửa lại | Đã đo (`dev`, GPU T4 và CPU), **bản sửa do AI soạn, chưa có thành viên xác nhận** (xem mục dưới) |
| Đa ngữ trực tiếp (SigLIP multilingual) | Câu tiếng Việt, mô hình `google/siglip-base-patch16-256-multilingual` (revision `8952a4ea…`) | Đã đo (`dev`, GPU T4). **Khác điều kiện Việt trực tiếp ở cả encoder ảnh và kiến trúc, không chỉ ở cách xử lý tiếng Việt** (xem mục diễn giải) |

Bản dịch được tạo **một lần** và lưu trong `data/annotations/corpus_v3_queries_en_single_review.json` (80 câu, khớp nhãn đã review; file `corpus_v3_queries_en.json` là bản của nhãn cũ) cùng model, revision và tham số (beam 4, độ dài tối đa 128). Benchmark chỉ đọc file này nên mọi lần chạy dùng cùng một bản dịch. Nếu nhãn tiếng Việt đổi sau khi review, bản dịch cũ bị báo lỗi thời thay vì bị dùng nhầm; lệnh `translate` chỉ dịch lại các câu đã đổi và giữ nguyên các bản người đã sửa.

**Về model dịch.** Nhánh chính của `opus-mt-vi-en` chỉ có trọng số `.bin`, mà `transformers` từ chối nạp `.bin` với torch 2.5.1 (CVE-2025-32434). Repo dùng commit `5611f346…` là bản `safetensors` do bot chuyển đổi chính thức của Hugging Face (SFconvertbot, PR #3) và pin đúng commit đó. Model `vinai/vinai-translate-vi2en-v2` trả lỗi truy cập 401 khi tôi truy vấn danh sách nhánh nên chưa thử; nếu nhóm có tài khoản Hugging Face được cấp quyền thì có thể thử làm điều kiện dịch thứ hai.

## Ai đã sửa bản dịch

Bản sửa hiện có (70 câu trong 80 câu) do **Claude (AI)** soạn, chỉ dựa vào nghĩa của câu tiếng Việt gốc, **trước khi** xem kết quả tìm kiếm. Chưa có thành viên nào đọc. Thông tin này nằm trong `review_log` của file dịch và được chép vào `config.query_condition` của từng báo cáo benchmark, nên không thể bị hiểu nhầm là bản người sửa.

Các chỗ tiếng Việt vốn mơ hồ (cột `note` trong `artifacts/review/translations.csv`) cần người xem video để quyết: "áo kẻ đỏ" là kẻ sọc hay kẻ ô, "ấm" là ấm đun hay ấm trà, "bình" là bình/jug hay bình hoa, "tập giấy" là xấp giấy hay cuốn sổ.

**Khi một thành viên đã thật sự đọc và đồng ý/sửa** thì nạp lại bằng tên của chính họ:

```powershell
.venv\Scripts\python.exe -m evaluation.translate_queries import-csv --reviewer "Tên thành viên"
```

Chỉ khi đó báo cáo mới được ghi "bản dịch do thành viên X kiểm tra". Nếu thành viên sửa khác bản AI thì phải chạy lại điều kiện `en-reviewed` và đo lại.

## Cách chạy lại

```powershell
# 1. Dịch (một lần; chạy lại chỉ dịch câu mới hoặc câu đã đổi)
.venv\Scripts\python.exe -m evaluation.translate_queries translate

# 2. Cho thành viên đọc và sửa bản dịch (tùy chọn)
.venv\Scripts\python.exe -m evaluation.translate_queries export-csv      # -> artifacts\review\translations.csv
#    điền cột en_reviewed ở những câu dịch sai, lưu CSV UTF-8, rồi:
.venv\Scripts\python.exe -m evaluation.translate_queries import-csv

# 3. Chạy benchmark (dùng lại index đã cache, khoảng 1 phút)
.venv\Scripts\python.exe -m evaluation.corpus_v2_benchmark --device cpu --split dev --labels data\annotations\corpus_v3_labels_single_review.json --absent data\annotations\corpus_v3_absent_single_review.json --translations data\annotations\corpus_v3_queries_en_single_review.json --keyframe-min-gap-s 5 --query-source en-machine --output artifacts\en-machine.json
#    --query-source: vi (mặc định) | en-machine | en-reviewed

# 4. So sánh theo cặp
.venv\Scripts\python.exe -m evaluation.compare_runs artifacts\vi.json artifacts\en-machine.json --split dev --name-a "Việt trực tiếp" --name-b "Dịch máy" --group-by category
```

Lần đầu chạy điều kiện `vi` mất khoảng 24 phút trên CPU để dựng index của 16 video `dev`; các lần sau dùng lại index. **`test` chỉ chạy một lần ở cuối**, sau khi mọi lựa chọn đã chốt trên `dev`.

## Chất lượng bản dịch máy

Bản dịch có nhiều câu tốt nhưng có lỗi hệ thống, và các lỗi này ảnh hưởng tới kết luận:

- **Màu "be" (beige)** bị dịch thành nhiều từ vô nghĩa: "bergabe", "bead", "berry", "beagle", "bellet". Màu này xuất hiện ở nhiều truy vấn.
- **"Ấm" (ấm đun nước)** bị dịch là "warm"; "áo kẻ đỏ" bị dịch thành "red man"; "áo kẻ ô" bị dịch là "umbrella".
- "Ở cuối đoạn" bị dịch là "at the end of the sentence" (sai nghĩa).
- Một số câu mất chủ ngữ hoặc đảo nghĩa.

Vì vậy điều kiện dịch máy đo **chất lượng của pipeline dịch hiện có**, không phải giới hạn của phương pháp dịch nói chung. Điều kiện "người sửa" tách được phần lỗi do bước dịch.

## Kết quả chính: `dev`, GPU Tesla T4, nhãn đã review (60 truy vấn)

Cả bốn điều kiện chạy trên **cùng một máy** (Kaggle, Tesla T4, fp16, Python 3.13.16, torch 2.11.0+cu130, transformers 4.57.3, numpy 2.1.3; chi tiết ở [rq1-kaggle-t4-reviewed-environment.json](benchmark-results/rq1-kaggle-t4-reviewed-environment.json)), cùng 62 video, cùng nhãn, cùng thuật toán tìm kiếm. SHA-256 của nhãn, nhãn vắng mặt và manifest trong cả 4 báo cáo **trùng khớp** với file trong repo, và lệnh chạy dùng đúng các file `_single_review` (ghi trong `config.command`). Chỉ `dev` được chạy (`test` có 0 truy vấn trong mọi báo cáo). Thời gian dựng index và truy vấn: Việt 89 s, dịch máy 29 s, dịch có sửa 29 s, đa ngữ 71 s (chưa tính thời gian tải model).

| Chỉ số | Việt (SigLIP2) | Dịch máy | Dịch có sửa (AI nháp) | Đa ngữ (Việt) |
|---|---:|---:|---:|---:|
| Keyframe Hit@1 | 24 (40,0%) | 21 (35,0%) | 22 (36,7%) | 15 (25,0%) |
| Keyframe Hit@5 | 45 (75,0%) | 48 (80,0%) | 51 (85,0%) | 46 (76,7%) |
| Temporal R@1, tIoU≥0,5 | 11 (18,3%) | 10 (16,7%) | 11 (18,3%) | 8 (13,3%) |
| Temporal R@5, tIoU≥0,5 | 14 (23,3%) | 14 (23,3%) | 15 (25,0%) | 13 (21,7%) |
| Temporal R@5, tIoU≥0,3 | 42 (70,0%) | 37 (61,7%) | 35 (58,3%) | 29 (48,3%) |
| mIoU top 1 | 0,260 | 0,271 | 0,263 | 0,193 |

Kiểm định cặp (McNemar chính xác, hai phía) so với điều kiện Việt trực tiếp. Mỗi ô là "chỉ điều kiện kia đúng / chỉ Việt đúng; p":

| Chỉ số | Dịch máy | Dịch có sửa | Đa ngữ |
|---|---:|---:|---:|
| Keyframe Hit@1 | 6 / 9; p=0,61 | 6 / 8; p=0,79 | 3 / 12; **p=0,035** |
| Keyframe Hit@5 | 5 / 2; p=0,45 | 8 / 2; p=0,11 | 7 / 6; p=1,00 |
| Temporal R@1, tIoU≥0,5 | 5 / 6; p=1,00 | 6 / 6; p=1,00 | 6 / 9; p=0,61 |
| Temporal R@5, tIoU≥0,5 | 6 / 6; p=1,00 | 7 / 6; p=1,00 | 8 / 9; p=1,00 |
| Temporal R@5, tIoU≥0,3 | 7 / 12; p=0,36 | 7 / 14; p=0,19 | 6 / 19; **p=0,015** |

Dịch máy so với dịch có sửa: Hit@1 21→22 (p=1,00), Hit@5 48→51 (5 / 2; p=0,45), R@1 10→11 (p=1,00), R@5 tIoU≥0,5 14→15 (p=1,00), R@5 tIoU≥0,3 37→35 (p=0,79), mIoU 0,271→0,263. Không chỉ số nào có p<0,05.

Số liệu đầy đủ, kể cả tách theo `category`: [Việt vs dịch máy](benchmark-results/rq1-kaggle-t4-reviewed-compare-vi-vs-en-machine.json), [Việt vs dịch có sửa](benchmark-results/rq1-kaggle-t4-reviewed-compare-vi-vs-en-reviewed.json), [dịch máy vs dịch có sửa](benchmark-results/rq1-kaggle-t4-reviewed-compare-en-machine-vs-en-reviewed.json), [Việt vs đa ngữ](benchmark-results/rq1-kaggle-t4-reviewed-compare-vi-vs-multilingual-vi.json). Báo cáo gốc: [Việt](benchmark-results/rq1-kaggle-t4-reviewed-dev-vi.json), [dịch máy](benchmark-results/rq1-kaggle-t4-reviewed-dev-en-machine.json), [dịch có sửa](benchmark-results/rq1-kaggle-t4-reviewed-dev-en-reviewed.json), [đa ngữ](benchmark-results/rq1-kaggle-t4-reviewed-dev-multilingual-vi.json).

### Phân tích độ nhạy: kết luận có đổi nếu bỏ nhãn còn nghi ngờ không?

Sau khi review, 10 nhãn dev vẫn được đánh dấu `needs_recheck` (cửa sổ quá rộng, vật thể gọi tên chưa thống nhất, hoặc sự kiện mơ hồ) và 3 nhãn dev chưa được người xem (giữ OK mặc định). **Danh sách này được chốt trước khi có kết quả chạy**, nên việc loại chúng không phải chọn theo kết quả. Chạy lại phép so sánh sau khi bỏ 10 nhãn (50 truy vấn), rồi bỏ thêm 3 nhãn chưa được người xem (47 truy vấn): [rq1-kaggle-t4-reviewed-sensitivity.md](benchmark-results/rq1-kaggle-t4-reviewed-sensitivity.md).

- Các điều kiện dịch so với Việt trực tiếp vẫn **chưa phân biệt được** ở cả hai tập (mọi p ≥ 0,11 ở 50 truy vấn, mọi p ≥ 0,18 ở 47 truy vấn).
- Đa ngữ vẫn thấp hơn Việt trực tiếp ở đúng hai chỉ số đó: Hit@1 24→15 trở thành 19→10 (p=0,023 ở cả hai tập), R@5 tIoU≥0,3 trở thành 36→24 (p=0,017) và 35→23 (p=0,012). Không phép thử nào dưới ngưỡng Bonferroni.
- Hướng kết quả không đổi; chỉ số p lệch nhẹ. Đây là phân tích thăm dò, không thay thế cho việc xem lại các nhãn nghi ngờ bằng video.

### Diễn giải thận trọng

1. **Dịch Việt→Anh so với Việt trực tiếp: chưa phân biệt được.** Không phép thử nào trong 10 phép (hai điều kiện dịch × 5 chỉ số) có p<0,05, và hướng không nhất quán: dịch cao hơn ở Hit@5 (+3 và +6 truy vấn), thấp hơn ở R@5 tIoU≥0,3 (−5 và −7) và Hit@1 (−3 và −2). Điều này không có nghĩa hai hướng tương đương: với 60 truy vấn, thiếu bằng chứng khác với bằng chứng của sự giống nhau.
2. **Không có bằng chứng rằng sửa bản dịch giúp.** Lần chạy trước (nhãn chưa review) có tín hiệu gợi ý: dịch có sửa cao hơn dịch máy ở Hit@5, 51→56 (p=0,0625). Sau khi nhãn được sửa, tín hiệu đó mất: 48→51, p=0,45. Nên coi tín hiệu cũ là nhiễu hoặc do nhãn, không đưa nó vào kết luận.
3. **Encoder đa ngữ thấp hơn, nhưng bằng chứng yếu hơn lần trước.** Hit@1 (24→15; 3 / 12; p=0,035) và R@5 tIoU≥0,3 (42→29; 6 / 19; p=0,015) có p danh nghĩa dưới 0,05, **cả hai đều không vượt ngưỡng Bonferroni** cho 20 phép thử (5 chỉ số × 4 phép so sánh, ngưỡng ≈0,0025; hiệu chỉnh này bảo thủ vì các chỉ số có tương quan). Lần chạy trước, R@5 tIoU≥0,3 (p=0,0015) còn vượt ngưỡng; sau khi sửa nhãn thì không. Hướng khá nhất quán (mIoU 0,260→0,193; 4/5 chỉ số nhị phân thấp hơn, Hit@5 gần như bằng nhau 45 vs 46), nên đây là xu hướng đáng chú ý chứ chưa phải khác biệt được chứng minh.
4. **Điều kiện đa ngữ không chỉ khác ở "xử lý tiếng Việt".** Hai mô hình khác encoder ảnh, kiến trúc và dữ liệu huấn luyện, nên RQ1 không thể kết luận "mã hóa đa ngữ trực tiếp kém hơn dịch" một cách chung chung; chỉ có thể nói tối đa "SigLIP multilingual-base có xu hướng thấp hơn SigLIP2-base trên bộ dev này".
5. **Nghi vấn nhiễu từ tham số thuật toán (chưa kiểm chứng).** Thuật toán temporal (`score_quantile=0,70`, `relative_peak_threshold=0,50`, …) được thiết kế và chỉnh trên phân bố điểm của SigLIP2, còn điểm của encoder đa ngữ có phân bố khác (xem số ở lần chạy trước), nên các chỉ số temporal của nó có thể bị thiệt vì tham số không khớp. Hit@5, ít phụ thuộc thuật toán temporal, gần như bằng nhau giữa hai encoder (45 vs 46), phù hợp với giả thuyết nhưng không chứng minh. Muốn kết luận cần chỉnh lại tham số cho encoder đa ngữ trên `dev` rồi đo lại.
6. **Truy vấn vắng mặt (presence).** Ngưỡng hiện diện của mỗi điều kiện được chọn bằng cách tối đa hóa balanced accuracy **ngay trên `dev`**, nên các số này (Việt 0,763; dịch máy 0,758; dịch có sửa 0,830; đa ngữ 0,788) là số trong mẫu, lạc quan, và chưa được kiểm định. Chỉ có 11 truy vấn vắng mặt và mỗi điều kiện có ngưỡng và điểm vận hành khác nhau (độ nhạy từ 0,52 đến 0,93, độ đặc hiệu từ 0,73 đến 1,00), nên **không dùng bảng này để so sánh các điều kiện**.
7. **Số tuyệt đối không so được với bảng cũ.** Dev giờ còn 60 truy vấn (bỏ 4 nhãn sai), 14 truy vấn dev bị sửa câu hoặc cửa sổ, nên chênh lệch số tuyệt đối so với lần trước phản ánh việc đổi nhãn, không phải mô hình tốt lên hay kém đi. Một số cửa sổ sửa còn rất rộng (v2-vi-018: 46 giây) làm chỉ số keyframe dễ đạt hơn cho truy vấn đó.
8. **Đọc các số tuyệt đối cùng với mốc ngẫu nhiên.** [random-baseline.md](random-baseline.md) cho thấy Hit@1, Hit@5 và R@5 tIoU≥0,3 của ba điều kiện SigLIP2 hơn ngẫu nhiên rõ, nhưng **R@5 tIoU≥0,5 chưa phân biệt được khỏi ngẫu nhiên** (14 so với khoảng 10,5; p≈0,13) và encoder đa ngữ gần mốc hơn ở top-1 (Hit@1 p=0,06). Điều này khớp với việc nó thấp hơn ở mục 3, nhưng không thay đổi các kết luận so sánh ở trên.
9. **Không so sánh theo `category` bằng p.** Mỗi nhóm có 2–36 truy vấn; các bảng tách nhóm trong file JSON chỉ để mô tả.

## Kết quả lần chạy trước (nhãn CHƯA review, 64 truy vấn): chỉ để đối chiếu

**Không dùng bảng này làm kết quả.** Nhãn dùng ở đây sau đó bị review phát hiện có 17/60 nhãn dev đã chấm bị sai hoặc lệch. Cả bốn điều kiện chạy trên **cùng một máy** (Kaggle, Tesla T4, fp16, Python 3.13.16, torch 2.11.0+cu130, transformers 4.57.3, numpy 2.1.3; chi tiết ở [rq1-kaggle-t4-environment.json](benchmark-results/rq1-kaggle-t4-environment.json)), cùng video (đã kiểm tra SHA-256 đủ 62/62), cùng nhãn, cùng thuật toán tìm kiếm. Checksum nhãn/manifest/absent trùng với bản chạy local. Chỉ `dev` được chạy.

| Chỉ số | Việt (SigLIP2) | Dịch máy | Dịch có sửa (AI nháp) | Đa ngữ (Việt) |
|---|---:|---:|---:|---:|
| Keyframe Hit@1 | 24 (37,5%) | 21 (32,8%) | 22 (34,4%) | 15 (23,4%) |
| Keyframe Hit@5 | 51 (79,7%) | 51 (79,7%) | 56 (87,5%) | 48 (75,0%) |
| Temporal R@1, tIoU≥0,5 | 11 (17,2%) | 8 (12,5%) | 11 (17,2%) | 7 (10,9%) |
| Temporal R@5, tIoU≥0,5 | 14 (21,9%) | 14 (21,9%) | 19 (29,7%) | 12 (18,8%) |
| Temporal R@5, tIoU≥0,3 | 43 (67,2%) | 37 (57,8%) | 39 (60,9%) | 27 (42,2%) |
| mIoU top 1 | 0,249 | 0,214 | 0,249 | 0,177 |

Kiểm định cặp (McNemar chính xác, hai phía) so với điều kiện Việt trực tiếp. Mỗi ô là "chỉ điều kiện kia đúng / chỉ Việt đúng; p":

| Chỉ số | Dịch máy | Dịch có sửa | Đa ngữ |
|---|---:|---:|---:|
| Keyframe Hit@1 | 5 / 8; p=0,58 | 7 / 9; p=0,80 | 3 / 12; **p=0,035** |
| Keyframe Hit@5 | 4 / 4; p=1,00 | 7 / 2; p=0,18 | 6 / 9; p=0,61 |
| Temporal R@1, tIoU≥0,5 | 5 / 8; p=0,58 | 6 / 6; p=1,00 | 6 / 10; p=0,45 |
| Temporal R@5, tIoU≥0,5 | 7 / 7; p=1,00 | 9 / 4; p=0,27 | 8 / 10; p=0,81 |
| Temporal R@5, tIoU≥0,3 | 8 / 14; p=0,29 | 8 / 12; p=0,50 | 4 / 20; **p=0,0015** |

Dịch máy so với dịch có sửa: Hit@5 51→56 (5 / 0; p=0,0625), R@1 8→11 (p=0,38), R@5 tIoU≥0,5 14→19 (p=0,18), mIoU 0,214→0,249; không chỉ số nào có p<0,05.

Số liệu đầy đủ, kể cả tách theo `category`: [Việt vs dịch máy](benchmark-results/rq1-kaggle-t4-compare-vi-vs-en-machine.json), [Việt vs dịch có sửa](benchmark-results/rq1-kaggle-t4-compare-vi-vs-en-reviewed.json), [dịch máy vs dịch có sửa](benchmark-results/rq1-kaggle-t4-compare-en-machine-vs-en-reviewed.json), [Việt vs đa ngữ](benchmark-results/rq1-kaggle-t4-compare-vi-vs-multilingual-vi.json). Báo cáo gốc: [Việt](benchmark-results/rq1-kaggle-t4-dev-vi.json), [dịch máy](benchmark-results/rq1-kaggle-t4-dev-en-machine.json), [dịch có sửa](benchmark-results/rq1-kaggle-t4-dev-en-reviewed.json), [đa ngữ](benchmark-results/rq1-kaggle-t4-dev-multilingual-vi.json).

### Diễn giải của lần chạy trước (đã được thay bởi mục kết quả chính)

1. **Dịch Việt→Anh so với Việt trực tiếp: chưa phân biệt được.** Không chỉ số nào ở hai điều kiện dịch có p<0,05. Điều này không có nghĩa hai hướng tương đương: với 64 truy vấn, thiếu bằng chứng khác với bằng chứng của sự giống nhau. Hướng khác biệt không nhất quán giữa các chỉ số (dịch máy thấp hơn ở Hit@1 và mIoU, bằng nhau ở Hit@5 và R@5 tIoU≥0,5).
2. **Sửa bản dịch giúp nhẹ, chưa chắc chắn.** Dịch có sửa cao hơn dịch máy ở Hit@5 (5 truy vấn tốt hơn, 0 kém hơn, p=0,0625) và R@5; nhưng đó là 5 chỉ số, p sát ngưỡng, và bản sửa là bản AI nháp chưa có người kiểm tra.
3. **Encoder đa ngữ kém hơn rõ ở độ chính xác thời điểm.** Chỉ R@5 tIoU≥0,3 (43→27, 4 / 20, p=0,0015) còn đạt ngưỡng sau khi hiệu chỉnh Bonferroni cho 20 phép thử (5 chỉ số × 4 phép so sánh, ngưỡng ≈0,0025). Hit@1 (p=0,035) có p danh nghĩa dưới 0,05 nhưng **không** vượt ngưỡng hiệu chỉnh; Hit@5 và các chỉ số tIoU≥0,5 chưa phân biệt được. Kết quả đồng thời lệch hẳn về một phía (mIoU 0,249→0,177), nên đáng tin hơn là một p đơn lẻ, nhưng vẫn cần thận trọng.
4. **Hai điều kiện đa ngữ/SigLIP2 không chỉ khác ở "xử lý tiếng Việt".** Hai mô hình khác encoder ảnh, kiến trúc và dữ liệu huấn luyện, nên RQ1 không thể kết luận "mã hóa đa ngữ trực tiếp kém hơn dịch" một cách chung chung; chỉ có thể nói "SigLIP multilingual-base kém hơn SigLIP2-base trên bộ dev này".
5. **Nghi vấn nhiễu từ tham số thuật toán (chưa kiểm chứng).** Thuật toán temporal (`score_quantile=0,70`, `relative_peak_threshold=0,50`, …) được thiết kế và chỉnh trên phân bố điểm của SigLIP2. Phân bố điểm top-1 của hai encoder khác nhau (SigLIP2: min 0,049 / median 0,116 / max 0,160; multilingual: min 0,023 / median 0,102 / max 0,172), nên các chỉ số temporal của encoder đa ngữ có thể bị thiệt vì tham số không khớp, không hẳn vì encoder yếu hơn. Hit@5, vốn ít phụ thuộc thuật toán temporal, chênh ít hơn (51 vs 48, p=0,61), phù hợp với giả thuyết nhưng không chứng minh. Muốn kết luận cần chỉnh lại tham số cho encoder đa ngữ trên `dev` rồi đo lại.
6. **Truy vấn vắng mặt (presence).** Ngưỡng hiện diện của mỗi điều kiện được chọn bằng cách tối đa hóa balanced accuracy **ngay trên `dev`** (`calibration_dev`), nên các số này (Việt 0,736; dịch máy 0,742; dịch có sửa 0,825; đa ngữ 0,790) là số trong mẫu, lạc quan, và chưa được kiểm định. Chỉ có 11 truy vấn vắng mặt; không dùng bảng này để so sánh các điều kiện.
7. **Không so sánh theo `category` bằng p.** Mỗi nhóm có 8–15 truy vấn; các bảng tách nhóm trong file JSON chỉ để mô tả.

## Phép chạy thăm dò trên CPU (không phải kết quả chính)

Trước khi có GPU, các điều kiện Việt / dịch máy / dịch có sửa đã chạy trên CPU (torch 2.5.1+cpu, fp32, 64 truy vấn `dev` của **nhãn chưa review**) để kiểm tra pipeline. Các số này giữ lại để minh bạch và để chứng minh pipeline tái lập được, **không dùng làm bảng chính** vì encoder trên GPU chạy fp16 còn CPU chạy fp32.

| Chỉ số | Việt (CPU) | Dịch máy (CPU) | Dịch có sửa (CPU) |
|---|---:|---:|---:|
| Keyframe Hit@1 | 23 (35,9%) | 21 (32,8%) | 22 (34,4%) |
| Keyframe Hit@5 | 51 (79,7%) | 51 (79,7%) | 56 (87,5%) |
| Temporal R@1, tIoU≥0,5 | 9 (14,1%) | 8 (12,5%) | 10 (15,6%) |
| Temporal R@5, tIoU≥0,5 | 12 (18,8%) | 15 (23,4%) | 18 (28,1%) |
| Temporal R@5, tIoU≥0,3 | 42 (65,6%) | 40 (62,5%) | 38 (59,4%) |
| mIoU top 1 | 0,244 | 0,206 | 0,240 |

Hướng của kết quả trùng với bản GPU: không có phép so sánh nào dưới p=0,05; sửa bản dịch cải thiện Hit@5 so với dịch máy (p=0,0625). Số CPU và GPU của điều kiện Việt trực tiếp gần như trùng nhau: top-1 frame chỉ khác ở 1/64 truy vấn, Hit@1 là 23 (CPU) so với 24 (GPU). Tệp: [Việt](benchmark-results/rq1-dev-vi-direct-cpu.json), [dịch máy](benchmark-results/rq1-dev-en-machine-cpu.json), [dịch có sửa](benchmark-results/rq1-dev-en-reviewed-ai-draft-cpu.json) và ba file `rq1-dev-compare-*.json`.

## Hạn chế cần nêu trong báo cáo

- Mọi kết luận ở tài liệu này chỉ dựa trên `dev` và được viết trước lượt `test` cuối. Lượt `test` cuối (2026-12-20) chạy lại bốn điều kiện trên 9 truy vấn đã từng bị xem; kết quả mô tả ở [test-results.md](test-results.md) (chênh ròng tối đa 1 truy vấn giữa các điều kiện ở các chỉ số đếm) không dùng để sửa kết luận nào ở đây. 60 truy vấn thuộc 16 video và ít người nên có tương quan (p-value của McNemar giả định truy vấn độc lập, nên có xu hướng lạc quan); khoảng tin cậy rất rộng.
- 20 phép thử (5 chỉ số × 4 phép so sánh) nên mọi p gần 0,05 phải đọc cùng hiệu chỉnh đa phép thử; không phép thử nào của lần chạy trên nhãn đã review qua được ngưỡng Bonferroni.
- Nhãn do Codex soạn rồi **một** thành viên xem lại (không phải review kép độc lập, không có kappa giữa người với người; xem `data/annotations/reviews/corpus_v3_review_summary.json`). Tiền kiểm AI và người review bất đồng ở 23 nhãn; 10 nhãn dev còn `needs_recheck` và 3 nhãn dev chưa được người xem. Khi nhãn đổi, phải đo lại.
- Chỉ dùng một mô hình dịch và một cấu hình giải mã.
- (Lần chạy trước, nhãn cũ) Bản chạy GPU T4 của điều kiện `vi` khớp số công bố trước đây ở R@5 (14/64 và 43/64) nhưng vẫn lệch R@1 tIoU≥0,5 (11/64 so với 10/64) và mIoU (0,249 so với 0,242). Môi trường khác (torch, numpy, Python), nên chưa xác định được nguyên nhân; fp16 trên CUDA chỉ là một giải thích khả dĩ, chưa kiểm chứng. Bốn điều kiện trong bảng chính chạy cùng môi trường nên so sánh với nhau vẫn công bằng.
- Bản dịch "có sửa" do AI soạn, chưa được người kiểm tra; không được trình bày là bản người sửa.
- Điều kiện đa ngữ khác điều kiện còn lại ở encoder ảnh và kiến trúc; tham số thuật toán temporal chưa được chỉnh riêng cho encoder này (xem diễn giải mục 5).
- Truy vấn do Codex soạn và nhãn cũng do Codex soạn, chưa độc lập; dữ liệu là video tự quay, có người thật, không công khai được.
