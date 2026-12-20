# RQ3: tiền xử lý tiếng Việt có ảnh hưởng đến định vị không?

> **Trạng thái 2026-12-20: đã chạy một lượt trên Kaggle T4 (chỉ `dev`), kết quả ở mục 8.** Các mục 1 đến 6 (phạm vi, điều kiện, giả thuyết, quy tắc phân tích, hạn chế) được viết và chốt **trước khi chạy** và không được sửa theo kết quả; mục 8 áp dụng đúng các quy tắc đó. Kết quả là **thăm dò**: một lượt chạy, 60 truy vấn có tương quan, chưa đụng đến `test`.

Đề cương hỏi RQ3: tiền xử lý tiếng Việt (chuẩn hóa dấu, tách từ bằng VnCoreNLP/underthesea) ảnh hưởng thế nào đến chất lượng? Ở đây trả lời cho hệ thống hiện tại: truy vấn tiếng Việt đưa **thẳng** vào hai encoder ảnh-văn bản (SigLIP2 và SigLIP đa ngữ), đo trên `dev` với nhãn đã được review.

## 1. Phạm vi: đo gì, không đo gì

Đo: ba biến đổi trên chính câu tiếng Việt, ở cả hai encoder.

Không đo (cần nói rõ khi bảo vệ):
- **Chuẩn hóa NFC không chạy riêng.** Cả 80 truy vấn đã ở dạng NFC và NFC(NFD(x)) trả đúng câu gốc ở cả 80 câu (kiểm tra trong `evaluation/vi_preprocess.py` và test), nên chạy "NFC" chỉ là chạy lại câu gốc. Thứ có nghĩa để đo là độ nhạy khi đầu vào **chưa** chuẩn hóa (NFD).
- **Đặt dấu thanh kiểu cũ/mới (hòa/hoà, thúy/thuý):** trong 151 từ khác nhau của bộ truy vấn chỉ có một từ ("quả") thuộc nhóm này, không đủ để đo.
- **VnCoreNLP** (cần Java): không dùng; chỉ dùng underthesea 9.5.0, một bộ tách từ duy nhất.
- **Bỏ dấu và tách từ trên đường dịch Việt→Anh** (RQ1): không đo.
- **Khôi phục dấu bằng mô hình** cho câu gõ không dấu: không đo.
- Biến thể là **mô phỏng** (NFD, bỏ dấu máy móc), không phải lỗi gõ thật của người dùng.

## 2. Các điều kiện

Hai encoder nhân bốn dạng truy vấn, chạy trong **một lượt** trên cùng GPU và cùng file nhãn (điều kiện gốc `vi` và `multilingual-vi` chạy lại ở đây, nên không dùng lại kết quả RQ1 vì checksum nhãn khác, xem [rq1-translation-branch.md](rq1-translation-branch.md)).

| Dạng truy vấn | SigLIP2 | SigLIP đa ngữ | Ví dụ: "Hộp ngũ cốc Krave nằm ở phía trước bàn ăn" |
|---|---|---|---|
| câu gốc (NFC) | `vi` | `multilingual-vi` | nguyên văn |
| `nfd`: Unicode phân rã | `vi-nfd` | `multilingual-vi-nfd` | dấu tách thành ký tự riêng |
| `nodiac`: bỏ dấu, đ thành d | `vi-nodiac` | `multilingual-vi-nodiac` | "Hop ngu coc Krave nam o phia truoc ban an" |
| `seg`: tách từ underthesea | `vi-seg` | `multilingual-vi-seg` | "Hộp_ngũ_cốc Krave nằm ở phía trước bàn ăn" |

Các biến thể được tính **một lần ở máy local** vào `data/annotations/corpus_v3_queries_vi_variants.json` (có checksum, có kiểm tra lỗi thời so với nhãn, và `nfd`/`nodiac` được tính lại để phát hiện sửa tay); Kaggle chỉ đọc file này, không cài underthesea. Hai điều kiện dùng chung một index mỗi encoder, nên khác biệt chỉ đến từ chữ truy vấn.

Số liệu về dữ liệu: cả 80 truy vấn có dấu (bỏ dấu đổi cả 80 câu); 78/80 câu đổi khi tách từ (trung bình 2,1 dấu `_` mỗi câu). Bỏ dấu gây nhập nhằng thật: "đỏ" và "đồ" cùng thành "do", "cầm" và "cam" thành "cam", "đưa" và "đũa" thành "dua", "đứng", "dùng", "dụng" thành "dung"...

## 3. Phép đo cơ chế (làm trước, không dùng benchmark)

Đo bằng [scripts/rq3_token_stats.py](../scripts/rq3_token_stats.py), kết quả ở [rq3-token-stats.json](benchmark-results/rq3-token-stats.json):

| Encoder (tokenizer) | Dạng | Token TB | Token tối đa | Số câu dãy token khác câu gốc |
|---|---|---:|---:|---:|
| SigLIP2 (Gemma) | gốc | 14,3 | 18 | 0/80 |
| | `nfd` | 37,4 | 53 | 80/80 |
| | `nodiac` | 16,1 | 22 | 80/80 |
| | `seg` | 17,3 | 24 | 78/80 |
| SigLIP đa ngữ (SentencePiece) | gốc | 29,0 | 39 | 0/80 |
| | `nfd` | 29,0 | 39 | **0/80** |
| | `nodiac` | 19,4 | 26 | 80/80 |
| | `seg` | 26,9 | 36 | 78/80 |

Điều rút ra:
- **Không câu nào vượt 64 token** ở bất kỳ dạng nào, nên không có hiện tượng bị cắt cụt gây nhiễu.
- **Đa ngữ + NFD cho dãy token giống hệt câu gốc** (tokenizer tự chuẩn hóa), nên `multilingual-vi-nfd` là **phép kiểm soát âm tính**: kết quả phải giống hệt `multilingual-vi`. Nếu khác, khác biệt đó là nhiễu của chính quá trình chạy (không đo được từ tokenizer) và dùng làm mức nhiễu nền.
- SigLIP2 + NFD: dấu thanh tách thành token rời, câu dài gấp 2,6 lần về số token.
- `seg`: SigLIP2 giữ `_` thành một token riêng giữa các âm tiết ("phụ", "_", "nữ"); tokenizer đa ngữ **xóa** `_` nên các âm tiết dính nhau ("hộpngũcốc"). Hai encoder nhận hai biến đổi khác nhau từ cùng một câu tách từ.

## 4. Giả thuyết đặt trước

Hướng dự đoán, viết trước khi có kết quả. Chưa dự đoán độ lớn.

| | Giả thuyết | Điều kiện | Dự đoán |
|---|---|---|---|
| H0 | Kiểm soát âm tính | `multilingual-vi-nfd` so với `multilingual-vi` | Dãy token giống hệt nên kết quả từng truy vấn giống hệt (nếu GPU tất định); chênh lệch nếu có là nhiễu nền |
| H1 | Đầu vào chưa chuẩn hóa làm SigLIP2 kém đi | `vi-nfd` so với `vi` | Kém hơn (dấu thanh vỡ thành token rời) |
| H2 | Gõ không dấu làm kém đi ở cả hai encoder | `vi-nodiac` và `multilingual-vi-nodiac` so với bản gốc | Kém hơn; chưa dự đoán encoder nào chịu ảnh hưởng nặng hơn |
| H3 | Tách từ **không** giúp ích | `vi-seg` và `multilingual-vi-seg` so với bản gốc | Không cải thiện (có thể kém đi): cả hai tokenizer là subword huấn luyện trên văn bản không tách từ; một cải thiện có ý nghĩa sẽ **trái** dự đoán này |

H3 đối lập trực tiếp giả thuyết trong đề cương (tách từ giúp ích cho tiếng Việt). Cả hai kết quả đều được báo cáo như nhau.

## 5. Cách phân tích và quy tắc diễn giải

- Cùng phương pháp với RQ1 ([compare_runs](../evaluation/compare_runs.py)): so sánh cặp theo từng truy vấn, kiểm định McNemar chính xác hai phía trên 5 chỉ số nhị phân (Hit@1, Hit@5, R@1 tIoU 0,5, R@5 tIoU 0,5, R@5 tIoU 0,3), kèm số truy vấn bất đồng hai chiều, khoảng tin cậy Wilson và mIoU. Chỉ mô tả, không dùng p-value cho mIoU.
- **Họ kiểm định:** 5 phép so sánh (trừ phép kiểm soát H0) nhân 5 chỉ số là **25 phép thử**, nên ngưỡng Bonferroni là 0,05/25 = **0,002**. Phép kiểm soát H0 báo cáo riêng.
- "Có ảnh hưởng" chỉ khi p < 0,002 **cùng chiều với dự đoán** ở ít nhất một chỉ số. p từ 0,002 đến 0,05 chỉ là "gợi ý", không kết luận. p ≥ 0,05 là "chưa phân biệt được", **không** phải "không ảnh hưởng".
- Với 60 truy vấn dev, kiểm định chỉ phát hiện được hiệu ứng lớn (kiểu p < 0,002 cần chênh lệch gần như một chiều, chẳng hạn 10 truy vấn đổi từ đúng sang sai mà không có truy vấn nào đổi ngược lại). Vì vậy kết quả âm tính ít thông tin.
- Báo cáo đầy đủ mọi phép so sánh kể cả kết quả không như dự đoán; không bỏ biến thể nào sau khi thấy kết quả.

## 6. Hạn chế biết trước khi chạy

- Chỉ `dev`: 60 truy vấn có đáp án (16 video) và 11 truy vấn vắng mặt; truy vấn cùng video có tương quan; `test` chưa chạm và không dùng ở đây.
- Các siêu tham số tìm đoạn (ngưỡng đỉnh, phân vị điểm, NMS) được chỉnh trên SigLIP2 với câu gốc, nên có thể thiên vị có lợi cho điều kiện gốc ở các chỉ số thời gian; giả thuyết này chưa kiểm chứng.
- Nhãn do AI soạn rồi một thành viên xem lại; còn 10 nhãn dev `needs_recheck` (xem RQ1).
- Mỗi điều kiện chạy một lần; chưa đo độ lặp lại trên GPU (phép kiểm soát H0 cho một ước lượng thô).
- Biến thể là mô phỏng, một bộ tách từ duy nhất, một mô hình tách từ không chuyên cho miền video đời thường.
- Hai encoder khác nhau về nhiều thứ ngoài tokenizer, nên không suy ra so sánh "encoder nào mạnh hơn" từ RQ3; chỉ so sánh trong cùng encoder.

## 7. Cách chạy

1. Chạy kiểm tra thử (không tốn GPU), bước kiểm tra "dry-run" trong [kaggle-guide.md](kaggle-guide.md), mục RQ3.
2. Chạy `scripts/kaggle_rq3.py` trên Kaggle (GPU T4). Mỗi encoder dựng index một lần, các điều kiện còn lại chỉ chạy truy vấn, nên cùng cỡ thời gian với lần chạy RQ1 (ở RQ1 mỗi điều kiện mất từ khoảng nửa phút đến vài phút sau khi index đã có).
3. Gửi lại `rq3-results.zip`. Kết quả sẽ được chép vào `docs/benchmark-results/rq3-kaggle-t4-*.json` và điền vào mục dưới.
4. Tính lại biến thể ở máy local khi nhãn đổi: `python -m evaluation.vi_preprocess build` (cần `pip install underthesea`, nên cài trong môi trường riêng để không làm lệch torch/numpy của dự án); test sẽ báo lỗi nếu quên.

## 8. Kết quả

Chạy ngày 2026-12-20 trên Kaggle (Tesla T4, Python 3.13.16, torch 2.11.0+cu130, transformers 4.57.3), một lượt cho cả 8 điều kiện. Báo cáo gốc: `docs/benchmark-results/rq3-kaggle-t4-dev-*.json` (8 file), `rq3-kaggle-t4-compare-*.{json,md}` (6 cặp) và `rq3-kaggle-t4-environment.json`. Trạng thái mọi báo cáo: `EXPLORATORY_DEV`.

### 8.1 Đã kiểm tra trước khi đọc số

Cả 8 báo cáo được giải nén vào thư mục riêng và đối chiếu: split `dev`, chạy trên `cuda`, checksum nhãn (`27209185…`), nhãn vắng mặt (`db96c44b…`), manifest (`4e872ae5…`) và file biến thể (`d7b0e5ad…`) đều khớp bản trong repo; đúng model và revision cho từng encoder; 60 truy vấn có đáp án và 11 truy vấn vắng mặt; không truy vấn nào bị loại; `test` có 0 truy vấn; lệnh đã chạy chứa đúng `--query-variant` của từng điều kiện. Log không có dòng lỗi hay cảnh báo nào. `compare_runs` chấp nhận cả 6 cặp (cùng checksum đầu vào).

### 8.2 Số truy vấn đúng trên 60 (dev) và mIoU

| Điều kiện | Hit@1 | Hit@5 | R@1 (tIoU 0,5) | R@5 (tIoU 0,5) | R@5 (tIoU 0,3) | mIoU |
|---|---:|---:|---:|---:|---:|---:|
| `vi` (SigLIP2, gốc) | 24 | 45 | 11 | 14 | 42 | 0,260 |
| `vi-nfd` | 6 | 36 | 1 | 8 | 23 | 0,090 |
| `vi-nodiac` | 15 | 44 | 13 | 22 | 37 | 0,211 |
| `vi-seg` | 13 | 44 | 5 | 15 | 39 | 0,179 |
| `multilingual-vi` (gốc) | 15 | 46 | 8 | 13 | 29 | 0,193 |
| `multilingual-vi-nfd` | 15 | 46 | 8 | 13 | 29 | 0,193 |
| `multilingual-vi-nodiac` | 19 | 44 | 8 | 9 | 25 | 0,177 |
| `multilingual-vi-seg` | 12 | 45 | 9 | 21 | 33 | 0,163 |

Không so hàng của SigLIP2 với hàng của đa ngữ để kết luận encoder nào hơn (xem mục 6): hai mô hình khác nhau ở cả phần ảnh.

### 8.3 So sánh cặp với câu gốc cùng encoder (McNemar chính xác hai phía)

Mỗi ô: số đúng của câu gốc → số đúng của biến thể (p). **In đậm** là p < 0,002 (ngưỡng Bonferroni cho 25 phép thử, mục 5).

| So sánh | Hit@1 | Hit@5 | R@1 (0,5) | R@5 (0,5) | R@5 (0,3) |
|---|---|---|---|---|---|
| `vi` → `vi-nfd` | **24 → 6 (0,0003)** | 45 → 36 (0,108) | 11 → 1 (0,0063) | 14 → 8 (0,238) | 42 → 23 (0,0034) |
| `vi` → `vi-nodiac` | 24 → 15 (0,064) | 45 → 44 (1,0) | 11 → 13 (0,804) | 14 → 22 (0,096) | 42 → 37 (0,383) |
| `vi` → `vi-seg` | **24 → 13 (0,001)** | 45 → 44 (1,0) | 11 → 5 (0,210) | 14 → 15 (1,0) | 42 → 39 (0,508) |
| `multilingual-vi` → `-nodiac` | 15 → 19 (0,424) | 46 → 44 (0,727) | 8 → 8 (1,0) | 13 → 9 (0,424) | 29 → 25 (0,541) |
| `multilingual-vi` → `-seg` | 15 → 12 (0,453) | 46 → 45 (1,0) | 8 → 9 (1,0) | 13 → 21 (0,115) | 29 → 33 (0,481) |
| `multilingual-vi` → `-nfd` (kiểm soát) | 15 → 15 (1,0) | 46 → 46 (1,0) | 8 → 8 (1,0) | 13 → 13 (1,0) | 29 → 29 (1,0) |

Số truy vấn đổi chiều (chỉ biến thể đúng / chỉ câu gốc đúng) ở các phép đáng chú ý: `vi-nfd` Hit@1 3 / 21; `vi-seg` Hit@1 **0 / 11**; `vi-nfd` R@5 (0,3) 10 / 29; `vi-nfd` R@1 (0,5) 1 / 11; `vi-nodiac` R@5 (0,5) 13 / 5 (biến thể tốt hơn); `multilingual-vi-seg` R@5 (0,5) 14 / 6 (biến thể tốt hơn). Bảng đầy đủ kèm khoảng tin cậy Wilson nằm trong các file `rq3-kaggle-t4-compare-*.md`; các file này còn có bảng theo nhóm câu hỏi (action/color/context...), **không dùng ở đây** vì tách nhóm làm tăng số phép thử vượt quá họ 25 phép đã đặt trước.

Trong họ 25 phép thử, chỉ **hai** phép vượt ngưỡng 0,002: `vi-nfd` Hit@1 (p = 0,0003) và `vi-seg` Hit@1 (p = 0,001). Thêm hai phép nằm giữa 0,002 và 0,05 (chỉ là "gợi ý"): `vi-nfd` R@5 (0,3) (p = 0,0034) và R@1 (0,5) (p = 0,0063). 21 phép còn lại có p ≥ 0,05.

### 8.4 Kết luận theo từng giả thuyết (áp dụng quy tắc mục 5)

| | Giả thuyết đặt trước | Kết quả | Kết luận |
|---|---|---|---|
| H0 | `multilingual-vi-nfd` giống hệt `multilingual-vi` | 0 truy vấn bất đồng ở cả 5 chỉ số, mIoU trùng đến mọi chữ số (0,1931) | **Đúng như dự đoán.** Mức nhiễu nền của đường truy vấn trong phiên này là 0. Chỉ chứng minh cho một cặp trong một phiên GPU, không chứng minh chạy lại ở máy khác sẽ cho đúng số này |
| H1 | NFD làm SigLIP2 kém đi | Cả 5 chỉ số đều giảm. Hit@1 24 → 6 (p = 0,0003, qua ngưỡng); R@5 (0,3) và R@1 (0,5) chỉ ở mức gợi ý; Hit@5 và R@5 (0,5) không phân biệt được. mIoU 0,260 → 0,090 | **Được ủng hộ** (đúng chiều, qua ngưỡng ở Hit@1). Khớp với cơ chế đã đo ở mục 3: dấu thanh vỡ thành token rời, độ dài tăng 2,6 lần |
| H2 | Bỏ dấu làm kém đi ở cả hai encoder | Không phép nào có p < 0,05. Chiều không nhất quán: SigLIP2 Hit@1 giảm (24 → 15, p = 0,064) nhưng R@5 (0,5) **tăng** (14 → 22, p = 0,096); đa ngữ Hit@1 **tăng** (15 → 19) còn R@5 (0,5) giảm (13 → 9) | **Chưa phân biệt được; không được ủng hộ cũng không bị bác bỏ.** Không đọc thành "bỏ dấu không ảnh hưởng" (kiểm định chỉ thấy hiệu ứng lớn) và cũng không đọc thành "bỏ dấu có lợi" (chiều đổi giữa các chỉ số) |
| H3 | Tách từ không giúp ích | SigLIP2: không có cải thiện có ý nghĩa ở chỉ số nào (chỉ R@5 (0,5) nhích 14 → 15, p = 1,0); Hit@1 giảm 24 → 13 (p = 0,001, qua ngưỡng), **0 truy vấn cải thiện so với 11 truy vấn kém đi**; bốn chỉ số còn lại không phân biệt được. Đa ngữ: không chỉ số nào có p < 0,05, hướng lẫn lộn (Hit@1 15 → 12; R@5 (0,5) 13 → 21 với p = 0,115) | **Không bị bác bỏ** ở cả hai encoder: không có cải thiện có ý nghĩa nào. Với SigLIP2, tách từ làm **kém đi** ở top-1 keyframe. Với đa ngữ, chưa phân biệt được |

**Độ nhạy (mục 8.7):** khi bỏ 10 nhãn dev còn nghi ngờ, kết luận H1 giữ nguyên (vẫn qua ngưỡng), nhưng kết quả H3 ở SigLIP2 (Hit@1) **xuống mức "gợi ý"** (p = 0,0039, trên ngưỡng 0,002); hướng không đổi.

Điểm đối lập với đề cương: giả thuyết "tách từ giúp ích cho tiếng Việt" **không được hỗ trợ** trong thí nghiệm này, ở cả hai encoder. Cần nói đúng phạm vi: đây là kết quả khi đưa **chuỗi có dấu gạch dưới** (đầu ra của underthesea) vào hai encoder subword **không được huấn luyện trên văn bản đã tách từ**. Vì biến thể `seg` chỉ thêm ký tự `_` vào câu gốc (đã kiểm tra), mọi ảnh hưởng đo được là ảnh hưởng của các dấu `_` đó; thí nghiệm này **không** trả lời câu hỏi mô hình được huấn luyện trên văn bản tách từ (kiểu PhoBERT) có hưởng lợi không.

### 8.5 Cơ chế: điều đã đo và điều chỉ là giả thuyết

- **Đã đo (mục 3):** tokenizer đa ngữ tự chuẩn hóa NFD về NFC, và kết quả kiểm soát H0 khớp hệ quả đó (hoàn toàn giống nhau). Đây là bằng chứng mạnh nhất của RQ3 vì dự đoán cụ thể được kiểm chứng cả hai chiều: SigLIP2 (dãy token khác) bị ảnh hưởng, đa ngữ (dãy token giống hệt) không đổi.
- **Chỉ là giải thích khả dĩ, chưa kiểm chứng:** SigLIP2 giữ `_` thành token riêng giữa các âm tiết nên làm nhiễu câu truy vấn; tokenizer đa ngữ xóa `_` làm các âm tiết dính vào nhau ("hộpngũcốc"). Chưa có thí nghiệm nào tách các nguyên nhân này (ví dụ thay `_` bằng một ký tự khác, hay chỉ nối âm tiết mà không có ký tự phân cách), nên không viết đó là nguyên nhân đã xác nhận.
- Bỏ dấu: số token tăng nhẹ ở SigLIP2 (14,3 → 16,1) và giảm ở đa ngữ (29,0 → 19,4), nhưng kết quả không cho hướng rõ, nên chưa có cơ chế nào được ủng hộ.

### 8.6 Hạn chế của kết quả này (ngoài mục 6)

- Một lượt chạy cho mỗi điều kiện; chưa lặp lại. H0 cho thấy đường truy vấn tất định trong một phiên, nhưng chưa đo độ biến thiên giữa các phiên hay giữa các GPU.
- Chỉ `dev`: 60 truy vấn trên 16 video, các truy vấn cùng video có tương quan, nên McNemar (coi các cặp là độc lập) có khuynh hướng cho p nhỏ hơn thực tế (cỡ mẫu hiệu dụng nhỏ hơn 60). `Hit@1 = 24 → 6` đủ lớn để chịu được điều này, nhưng các kết quả sát ngưỡng thì không.
- Siêu tham số tìm đoạn được chỉnh trên SigLIP2 với câu gốc. Điều này có thể làm các chỉ số thời gian (R@k, mIoU) của biến thể trông kém hơn thực tế; Hit@k đi qua đường tìm keyframe chứ không qua bước tìm đoạn nên không chịu các siêu tham số tìm đoạn đó, và hai kết quả vượt ngưỡng ở trên đều là Hit@1; tuy nhiên khoảng cách tối thiểu 5 giây giữa các keyframe cũng là một lựa chọn chung của hệ thống mà tôi chưa kiểm tra có thiên vị theo encoder hay không. Cả hai điều này chưa được kiểm chứng (không chạy lại với siêu tham số chỉnh riêng cho từng biến thể).
- Nhãn gốc do AI soạn, người review chỉ xem lại; 10 nhãn dev `needs_recheck` chưa được xem lại bằng cách xem video, và chưa chạy phân tích độ nhạy bỏ 10 nhãn này cho RQ3. Cả 8 điều kiện dùng chung nhãn nên một nhãn sai tác động lên mọi điều kiện như nhau; lập luận này hợp lý nhưng chưa được kiểm chứng.
- Biến thể là mô phỏng (NFD và bỏ dấu máy móc), một bộ tách từ, và không đo chuẩn hóa NFC riêng; không đo trên đường dịch Việt→Anh.
- RQ3 không dùng `test`: lượt `test` cuối (2026-12-20) chỉ chạy bốn điều kiện của RQ1, không chạy biến thể tiền xử lý nào, và không dùng để chọn biến thể.

### 8.7 Độ nhạy: kết luận có đổi nếu bỏ nhãn dev còn nghi ngờ không?

**Phân tích thêm sau khi có kết quả 8.2 đến 8.6** (thăm dò, không nằm trong thiết kế đặt trước), theo đúng cách đã làm ở [RQ1](rq1-translation-branch.md): bỏ 10 nhãn dev đánh dấu `needs_recheck` (còn 50 truy vấn), rồi bỏ thêm 3 nhãn chưa được người xem (còn 47). Hai danh sách này được chốt ở lượt review 2026-12-19, **trước** khi có bất kỳ kết quả RQ3 nào. Dùng đúng 8 báo cáo đã có, không chạy lại gì. Bảng đầy đủ: `docs/benchmark-results/rq3-kaggle-t4-sensitivity-{50,47}-*.{json,md}`.

Còn 50 truy vấn (số đúng gốc → biến thể, p của McNemar chính xác; **đậm** là p < 0,002):

| So sánh | Hit@1 | Hit@5 | R@1 (0,5) | R@5 (0,5) | R@5 (0,3) |
|---|---|---|---|---|---|
| `vi` → `vi-nfd` | **19 → 5 (0,0013)** | 35 → 31 (0,503) | 8 → 1 (0,039) | 10 → 7 (0,607) | 36 → 18 (0,0021) |
| `vi` → `vi-nodiac` | 19 → 12 (0,144) | 35 → 35 (1,0) | 8 → 12 (0,388) | 10 → 18 (0,057) | 36 → 29 (0,144) |
| `vi` → `vi-seg` | 19 → 10 (0,0039) | 35 → 35 (1,0) | 8 → 4 (0,388) | 10 → 12 (0,754) | 36 → 32 (0,289) |
| `multilingual-vi` → `-nodiac` | 10 → 16 (0,146) | 37 → 36 (1,0) | 6 → 7 (1,0) | 10 → 8 (0,754) | 24 → 22 (0,804) |
| `multilingual-vi` → `-seg` | 10 → 7 (0,375) | 37 → 37 (1,0) | 6 → 6 (1,0) | 10 → 17 (0,167) | 24 → 28 (0,455) |
| `multilingual-vi` → `-nfd` (kiểm soát) | 10 → 10 (1,0) | 37 → 37 (1,0) | 6 → 6 (1,0) | 10 → 10 (1,0) | 24 → 24 (1,0) |

- **H0 và H1 giữ nguyên.** Kiểm soát vẫn giống hệt. NFD vẫn làm SigLIP2 kém hẳn: Hit@1 19 → 5 (p = 0,0013 ở 50 truy vấn, p = 0,0003 ở 47 truy vấn), qua ngưỡng ở cả hai tập.
- **H3 yếu đi ở SigLIP2.** Hit@1 của `vi-seg` vẫn chỉ giảm (50: 19 → 10 với 0 truy vấn cải thiện và 9 kém đi; 47: giống hệt), nhưng p = **0,0039**, không còn dưới ngưỡng 0,002. Nguyên nhân cụ thể: khi bỏ nhãn nghi ngờ, số truy vấn kém đi giảm từ 11 xuống 9, và với 9 truy vấn một chiều và 0 chiều kia, giá trị p nhỏ nhất có thể đạt được chính là 0,0039. Theo quy tắc ở mục 5, kết luận chỉ còn là **"gợi ý"**, không còn là "có ảnh hưởng". Hướng và độ lớn không đổi, nên không có bằng chứng tách từ giúp ích; nhưng cũng không nên nói "tách từ làm hại SigLIP2" ở mức chắc chắn.
- **H2 vẫn chưa phân biệt được.** Không phép nào dưới 0,05 ngoài NFD; chiều vẫn lẫn lộn (SigLIP2 R@5 (0,5) 10 → 18, p = 0,057 ở 50 truy vấn và 0,092 ở 47 truy vấn).
- **Đa ngữ:** vẫn không phép nào có ý nghĩa; `-seg` R@5 (0,5) 10 → 17 (p = 0,167; 47 truy vấn: 9 → 17, p = 0,096).
- **47 truy vấn:** cùng hình ảnh với 50 truy vấn; phép qua ngưỡng duy nhất vẫn là `vi-nfd` Hit@1.

Kết luận của mục này: ba kết quả chính của RQ3 (kiểm soát H0 giống hệt, NFD làm hại SigLIP2, tách từ không giúp) đều giữ nguyên hướng; mức chắc chắn của "tách từ làm hại SigLIP2 ở Hit@1" là mức dễ thay đổi nhất và nên được nêu là "gợi ý".
