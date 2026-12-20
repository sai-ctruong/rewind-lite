# RQ2: hệ thống yếu ở loại truy vấn nào?

> **Trạng thái 2026-12-20:** loại truy vấn do **một thành viên (Trần Minh Huy) xác nhận cho cả 69 truy vấn**, không có người gắn thứ hai nên không có hệ số đồng thuận giữa người với người (`status: human_verified` trong `data/annotations/corpus_v3_query_types.json`). Lần điền đầu, theo lời người gắn, **không mở ba cột nháp AI** (không có cách kiểm chứng ngoài lời khai); sau đó 4 dòng được sửa sau khi một lượt rà soát nhất quán do AI thực hiện chỉ ra chỗ chưa đều, nên **nhãn cuối không còn độc lập hoàn toàn với AI** (xem mục Quy trình). Nhãn cuối khác nháp AI ở 3/69 truy vấn (1 dev, 2 test). Mọi bảng dưới đây chỉ là **mô tả** trên 60 truy vấn dev, không có kiểm định giữa các loại. Kết luận ở mục diễn giải rất thận trọng vì nhóm nhỏ và có yếu tố gây nhiễu mạnh (độ dài cửa sổ đáp án).

RQ2 hỏi: các lỗi của hệ thống tập trung ở loại truy vấn nào: **có yếu tố thời gian** (T), **có quan hệ không gian** (K), hay **nhiều thực thể** (N). Không chạy lại mô hình: các bảng được tính từ `per_query` của bốn báo cáo Kaggle đã có (nhãn đã review, xem [rq1-translation-branch.md](rq1-translation-branch.md)).

## Cách gắn loại truy vấn

Một truy vấn có thể thuộc nhiều loại hoặc không loại nào. Định nghĩa (quy ước của đề tài, đầy đủ trong `evaluation/query_types.py`):

| Mã | Loại | Tính khi | Không tính |
|---|---|---|---|
| T | `temporal_cue` | có từ chỉ thứ tự hoặc vị trí thời gian: "rồi", "sau khi", "trước khi", "lần nữa", "trong lúc", "khi", "vừa...vừa", "ở giữa đoạn" | hai hành động nối bằng "và" mà không có từ chỉ thời gian |
| K | `spatial_relation` | vị trí tương đối của thực thể này so với thực thể khác: "cạnh", "bên phải/trái", "trước mặt", "phía trên", "đặt trên <vật>" | "trên bàn", "tại bàn" (bối cảnh); "quay sang phải" (hướng cơ thể) |
| N | `multi_entity` | từ hai thực thể (người hoặc vật) là các bên của một quan hệ (vị trí, trao nhận, rót vào, đến gần) hoặc được liệt kê song song | đối tượng của hành động đơn ("uống từ cốc"), dụng cụ ("dùng thìa"), mốc nền (bàn, mép bàn) |

Lưu ý về N: "thực thể" là người hoặc vật, nên một người và một vật vẫn là N nếu cả hai là các bên của cùng một quan hệ (vd. sách cạnh người, đưa quà cho bạn) hoặc được liệt kê song song. Cách kiểm tra: bỏ một thực thể đi, nếu câu mất nghĩa quan hệ thì tính N; nếu thực thể thứ hai chỉ là đối tượng, dụng cụ hoặc bối cảnh nền của một hành động đơn thì không tính. Thuộc tính như màu áo không phải thực thể. Vì hầu hết câu nói vị trí đều có hai thực thể nên K và N trùng nhau nhiều.

**Quy trình gắn nhãn, theo thứ tự thời gian:**

1. AI soạn bản nháp chỉ dựa vào chữ của câu truy vấn, trước khi tính bất kỳ bảng theo loại nào; 15/69 truy vấn được đánh dấu `mo_ho`.
2. Người gắn điền cột `human_types` cho cả 69 dòng trong `data/annotations/reviews/query_types_review.csv`, không mở ba cột nháp AI (lời khai của người gắn). Lần điền này khác nháp AI ở 6/69 dòng.
3. AI rà soát tính nhất quán giữa các dòng cùng dạng trong nhãn vừa điền và chỉ ra 4 dòng dev áp dụng định nghĩa chưa đều (v2-vi-024, 040, 047, 078). Người gắn **quyết định sửa cả 4**; lý do và giá trị ban đầu ghi trong cột `human_note` của 4 dòng này (và trong file JSON). Ba trong bốn dòng sửa (040, 078, 047) trở về đúng giá trị của nháp AI.
4. Nhãn cuối khác nháp AI ở 3/69 dòng: v2-vi-024 (dev), v3-vi-003 và v3-vi-005 (test, không dùng trong bảng).

Vì bước 3, **nhãn cuối chịu ảnh hưởng của AI**; muốn xem kết quả theo lần điền đầu (độc lập với AI) thì dùng mục độ nhạy bên dưới.

Phân bố trên 60 truy vấn dev (nhãn cuối):

| Tổ hợp | Số truy vấn |
|---|---:|
| không loại nào | 27 |
| chỉ T | 7 |
| T và N | 1 |
| K và N | 22 |
| chỉ K | 1 |
| chỉ N | 2 |

**K và N gần như trùng nhau**: 22 trong 23 truy vấn K cũng là N, và 22 trong 25 truy vấn N cũng là K. Với dữ liệu này không tách được tác động của "quan hệ không gian" khỏi "nhiều thực thể". Nhóm T chỉ có **8 truy vấn** (từ 8 video khác nhau; toàn bộ dev là 60 truy vấn từ 16 video).

## Kết quả của điều kiện chính (Việt trực tiếp, SigLIP2)

Khoảng tin cậy Wilson 95% trong ngoặc vuông. Các nhóm chồng lấn.

| Loại | N | Hit@5 | R@5 tIoU≥0,3 | R@1 tIoU≥0,5 | mIoU | Cửa sổ đáp án, trung vị |
|---|---:|---:|---:|---:|---:|---:|
| Tất cả | 60 | 75% [63–84] | 70% [57–80] | 18% [11–30] | 0,260 | 5,0 s |
| T: yếu tố thời gian | 8 | 75% [41–93] | 50% [22–78] | 12% [2–47] | 0,160 | 4,5 s |
| K: quan hệ không gian | 23 | 78% [58–90] | 83% [63–93] | 26% [13–46] | 0,332 | 11,0 s |
| N: nhiều thực thể | 25 | 80% [61–91] | 84% [65–94] | 28% [14–48] | 0,341 | 7,0 s |
| Không loại nào | 27 | 70% [52–84] | 63% [44–78] | 11% [4–28] | 0,220 | 5,0 s |

Bảng đầy đủ cho cả bốn điều kiện (Hit@1, Hit@5, R@1, R@5, mIoU) và danh sách truy vấn sai theo loại: [rq2-dev-by-query-type.md](benchmark-results/rq2-dev-by-query-type.md) (JSON cùng tên).

## Yếu tố gây nhiễu: độ dài cửa sổ đáp án

Chỉ số temporal phụ thuộc rất mạnh vào độ dài cửa sổ đáp án (điều kiện Việt trực tiếp):

| Độ dài cửa sổ đáp án | N | Hit@5 | R@5 tIoU≥0,3 | R@1 tIoU≥0,5 |
|---|---:|---:|---:|---:|
| dưới 5 s | 24 | 15/24 | 13/24 | 2/24 |
| 5 đến dưới 10 s | 17 | 13/17 | 11/17 | 1/17 |
| từ 10 s | 19 | 17/19 | 18/19 | 8/19 |

Cửa sổ dài là các truy vấn tả **trạng thái tĩnh** (vật đặt ở đâu, ai ngồi cạnh ai; category `object` trung vị 13 s với 9 truy vấn, `context` 11 s với 7 truy vấn), còn truy vấn hành động có trung vị 5 s (36 truy vấn). Phần lớn truy vấn K không phải hành động (18/23) và 17/25 truy vấn N không phải hành động, nên K có cửa sổ dài hơn hẳn (trung vị 11,0 s so với 5,0 s của nhóm không loại nào). **Vì vậy, việc K và N đạt R@5 tIoU≥0,3 cao hơn (83% và 84% so với 63%) không thể quy cho loại truy vấn**: cùng lúc nó khác ở độ dài cửa sổ và dạng truy vấn.

Kiểm soát một phần bằng cách chỉ lấy category `action` (36 truy vấn; T 5, K 5, N 8, không loại nào 24; cửa sổ trung vị 5,0 s ở nhóm T và 4,5 s ở nhóm không loại nào, nhưng vẫn còn 6 truy vấn action có cửa sổ từ 10 s). Điều kiện Việt trực tiếp, R@5 tIoU≥0,3: T 2/5, K 5/5, N 8/8, không loại nào 15/24 (62%). Với T, bốn điều kiện đều chỉ đúng 1 hoặc 2 trên 5 truy vấn (20 đến 40%), thấp hơn nhóm không loại nào (54 đến 67%). Nhưng **ở các chỉ số khác, nhóm T trong category action không thấp hơn**: Hit@1 3/5 so với 9/24, Hit@5 4/5 so với 17/24, mIoU 0,256 so với 0,228 (điều kiện `vi`). Như vậy chỉ riêng R@5 tIoU≥0,3 cho thấy T thấp hơn, còn khoảng cách mIoU thấy ở bảng đầy đủ (0,160) biến mất khi kiểm soát category. Bảng: [rq2-dev-action-only-by-query-type.md](benchmark-results/rq2-dev-action-only-by-query-type.md). **Mỗi nhóm chỉ có 5 đến 8 truy vấn, đây là phân tích thăm dò sau khi đã thấy yếu tố nhiễu, không phải giả thuyết đặt trước.**

## Độ nhạy theo cách gắn loại

Ba phiên bản nhãn, điều kiện `vi` (số truy vấn đúng / N). T không đổi ở cả ba (Hit@5 6/8, R@5 tIoU≥0,3 4/8), nên chỉ liệt kê K, N và "không loại nào":

| Chỉ số | Nhóm | Nháp AI | Người, lần điền đầu (không xem nháp AI) | Người, nhãn cuối |
|---|---|---:|---:|---:|
| Hit@5 | K | 17/22 (77%) | 17/22 (77%) | 18/23 (78%) |
| Hit@5 | N | 20/25 (80%) | 18/25 (72%) | 20/25 (80%) |
| Hit@5 | không loại nào | 19/27 (70%) | 20/26 (77%) | 19/27 (70%) |
| R@5 tIoU≥0,3 | K | 18/22 (82%) | 18/22 (82%) | 19/23 (83%) |
| R@5 tIoU≥0,3 | N | 21/25 (84%) | 20/25 (80%) | 21/25 (84%) |
| R@5 tIoU≥0,3 | không loại nào | 17/27 (63%) | 17/26 (65%) | 17/27 (63%) |

Hai cách gắn cách xa nhất (nháp AI so với lần điền đầu của người) lệch nhau tối đa 8 điểm phần trăm ở các nhóm bị ảnh hưởng, và **các kết luận bên dưới đúng với cả ba phiên bản**. Lần điền đầu được lưu nguyên trạng trước khi sửa: CSV `data/annotations/reviews/query_types_review_first_fill_2026-12-20.csv` và bảng [rq2-dev-by-query-type-first-fill.md](benchmark-results/rq2-dev-by-query-type-first-fill.md) (JSON cùng tên). Bản nháp AI được giữ để đối chiếu: [rq2-dev-by-query-type-ai-draft.md](benchmark-results/rq2-dev-by-query-type-ai-draft.md).

## Diễn giải thận trọng

1. **Tìm đúng khung hình (Hit@5) hầu như không phụ thuộc loại.** Điều kiện `vi`: 70 đến 80% ở cả bốn nhóm, khoảng tin cậy rộng và chồng nhau. Ở các điều kiện còn lại Hit@5 dao động 74 đến 96%, không có thứ tự nhất quán giữa các loại. Không có bằng chứng loại nào khó hơn về việc đưa khung hình đúng vào top 5.
2. **Yếu tố thời gian (T) có vẻ yếu hơn ở định vị khoảnh khắc, nhưng bằng chứng mỏng và một phần là nhiễu.** Ở bảng đầy đủ, nhóm T có mIoU thấp nhất (0,160 so với 0,260 toàn bộ) và R@5 tIoU≥0,3 là 50% (khoảng tin cậy 22 đến 78%). Kết quả này phù hợp với giả thuyết rằng hệ thống zero-shot tìm theo từng khung hình, không mô hình hóa thứ tự thời gian, nên "rồi", "sau khi", "lần nữa" không được dùng. Nhưng: (a) nhóm chỉ có 8 truy vấn; (b) bốn truy vấn T sai R@5 tIoU≥0,3 là v2-vi-022 (cửa sổ 3 s), 052 (4 s), 071 (6 s), 082 (2 s), tức ba trong bốn có cửa sổ không quá 4 s, nên không tách được "yếu tố thời gian" khỏi "cửa sổ ngắn"; (c) khi chỉ lấy category `action`, mIoU của nhóm T (0,256) không thấp hơn nhóm không loại nào (0,228) và Hit@1, Hit@5 cũng không thấp hơn; chỉ R@5 tIoU≥0,3 vẫn thấp hơn (2/5 so với 15/24). Kết luận an toàn: **hướng kết quả không mâu thuẫn với giả thuyết, nhưng dữ liệu hiện tại không đủ để khẳng định**.
3. **Không so được K với N.** Chúng trùng gần hết, nên chỉ có thể nói về một nhóm "quan hệ giữa các thực thể" chung. Nhóm này không khó hơn ở chỉ số nào; các chỉ số temporal cao hơn của nhóm này bị lẫn với độ dài cửa sổ và dạng truy vấn tĩnh (mục trên).
4. **Chênh lệch giữa các điều kiện tập trung ở nhóm K/N, không đồng đều giữa các loại.** R@5 tIoU≥0,3 của K và N giảm rõ khi đổi từ `vi` sang các điều kiện khác (K: 83% xuống 74%, 74%, 39%; N: 84% xuống 72%, 68%, 44% cho en-machine, en-reviewed, đa ngữ), còn nhóm không loại nào giảm ít hơn (63% xuống 59%, 48%, 56%). Hit@5 thì theo chiều ngược lại ở bản dịch có sửa (cao nhất hoặc ngang cao nhất ở cả bốn nhóm; K 96%, N 92%). Đây chỉ là việc tách theo nhóm cùng hướng chênh lệch của số đếm RQ1 toàn bộ (Hit@5: 45, 48, 51, 46; R@5 tIoU≥0,3: 42, 37, 35, 29), mà ở RQ1 các chênh lệch giữa `vi` và hai điều kiện dịch **không phân biệt được về mặt thống kê** (p ≥ 0,11). Ở đây không có kiểm định cho từng nhóm và nhóm nhỏ, nên chỉ coi là gợi ý cho hướng đào sâu, không phải phát hiện.
5. **Số liệu này không trả lời được** RQ2 theo nghĩa "loại nào khó nhất" một cách chắc chắn. Muốn trả lời cần nhiều truy vấn T hơn (vài chục, từ nhiều video), gắn có chủ ý với cửa sổ đáp án có độ dài tương đương giữa các loại.

## Hạn chế

- Loại truy vấn do **một** người gắn, không có người thứ hai nên không đo được đồng thuận giữa người với người; "3 dòng khác nháp AI" chỉ là mức bất đồng giữa người và AI. Việc không mở cột nháp AI ở lần điền đầu là lời khai của người gắn, và nhãn cuối đã bị ảnh hưởng bởi lượt rà soát của AI (4 dòng sửa), nên không nên mô tả nhãn cuối là "độc lập với AI".
- Còn một chỗ áp dụng định nghĩa có thể bị phản biện: v2-vi-024 ("Trên bàn của người áo be có ấm trắng và hộp ngũ cốc") được gắn K và N, trong khi định nghĩa xếp "trên bàn" vào bối cảnh không tính K; người gắn tính K từ cụm "trên bàn của người". Ảnh hưởng chỉ một truy vấn (mục độ nhạy). Hai truy vấn test (v3-vi-003, v3-vi-005) cũng khác nháp AI và không dùng trong bảng.
- Định nghĩa là quy ước của đề tài, có thể bị phản biện (ví dụ "và" nối hai hành động có phải yếu tố thời gian không).
- Chỉ có dev (60 truy vấn từ 16 video, truy vấn cùng video có tương quan); RQ2 không dùng `test` (9 truy vấn test đã được gắn loại; lượt `test` cuối chỉ báo cáo bốn điều kiện RQ1, không chia theo loại).
- Không có p-value giữa các loại: nhóm nhỏ, chồng lấn và độ dài cửa sổ gây nhiễu.
- Nhãn của chính các truy vấn đã được một thành viên xem lại nhưng còn 10 nhãn dev `needs_recheck` (xem RQ1).

## Chạy lại khi loại truy vấn thay đổi

Sửa cột `human_types` trong `data/annotations/reviews/query_types_review.csv` (file dùng dấu `;` giữa các cột để Excel tiếng Việt mở đúng; nhiều loại viết `K+N`, không loại nào viết `0`; **đóng file trong Excel trước khi chạy lệnh**, nếu không Windows chặn ghi), lưu dạng CSV UTF-8, rồi chạy **một lệnh trên một dòng**:

```powershell
.venv\Scripts\python.exe -m evaluation.rq2_run --reviewer "Trần Minh Huy"
```

Lệnh dựng lại `data/annotations/corpus_v3_query_types.json` rồi ghi hai bảng `docs/benchmark-results/rq2-dev-by-query-type.{json,md}` và `rq2-dev-action-only-by-query-type.{json,md}`. Nó không chạy lại mô hình và không đụng tới split test. Dòng đầu của lệnh in ra `trạng thái human_verified; 69 do người điền (X khác nháp), 0 là nháp AI`; nếu thấy `partially_human_verified` nghĩa là còn dòng để trống. Tên người chỉ nên là tên người thật sự đã điền cột này. Khi sửa nhãn, ghi giá trị cũ và lý do vào cột `human_note` để truy vết.
