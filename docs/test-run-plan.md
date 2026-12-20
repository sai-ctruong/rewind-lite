# Kế hoạch chạy `test` cuối (viết trước khi chạy)

> **Tài liệu này được viết ngày 2026-12-20, trước khi có bất kỳ số `test` nào của cấu hình hiện tại, và bị khóa bằng checksum khi chốt.** Vì bị khóa nên nó không ghi trạng thái hiện tại: xem `data/annotations/test_freeze.json` (trường `status`: `FROZEN` là đã chốt, `RUN_RECORDED` là đã chạy và ghi nhận) và `docs/test-results.md` (kết quả và nhật ký). Không sửa tài liệu này sau khi chốt: `evaluation.final_test_freeze check` báo lỗi nếu sửa.
>
> **Quyết định (2026-12-20):** người phụ trách đã chọn phương án mặc định của mục 7, tức chạy 9 truy vấn `test` hiện có với đầy đủ cảnh báo ở mục 1 và 5, thay vì không chạy hoặc gán nhãn mới trên 10 video chưa xem.

## 1. Điều phải nói trước: `test` không còn "mù"

Phép đo cuối thường được dùng làm số khách quan vì chưa ai chọn gì dựa trên nó. Với bộ dữ liệu này điều đó **không đúng hoàn toàn**, và phải nói như vậy khi bảo vệ:

| Lần dùng `test` | Dữ liệu | Hệ quả |
|---|---|---|
| T06 (tập 5 video cũ, 14 truy vấn test, nhãn do Codex soạn) | Tập khác với 62 video hiện tại | Không liên quan đến số liệu RQ1 đến RQ3; chỉ nêu để đủ lịch sử |
| Corpus v2: 20 truy vấn `test` trên video 1, 11, 21, 24, 43 ([baseline](corpus-v2-baseline.md)) | Cùng kho 62 video | Đã đo và xem kết quả. Nhãn `test` v2 sau đó bị thay toàn bộ bằng nhãn v3 trên video khác; tài liệu v3 ghi năm video mới "chưa từng được dùng trong các phép chọn cấu hình", hàm ý các video `test` cũ đã bị dùng. Các nhãn v2 đó **không còn trong tập hiện tại**, nhưng cấu hình hệ thống có thể từng được chọn khi có nhìn vào chúng; lịch sử đó chưa được rà lại đầy đủ |
| Corpus v3: 15 truy vấn `test` trên video 2, 3, 12, 13, 25, đo ngày 2026-11-19, hai lượt (không giới hạn và giới hạn 8 giây quanh đỉnh) ([báo cáo](corpus-v3-temporal-evaluation.md)) | **Cùng 5 video với 9 truy vấn `test` hiện tại** | Dự đoán của SigLIP2 trên các video này đã được xem, trên nhãn **trước** khi review. Lượt đó còn dẫn đến một quyết định (giữ thuật toán temporal cũ, không áp giới hạn 8 giây), tức là kết quả `test` đã ảnh hưởng một lựa chọn, dù là lựa chọn "không đổi" |

Vì vậy phép đo cuối này là **số mô tả công khai trên một tập nhỏ đã từng bị xem**, không phải bằng chứng xác nhận độc lập. Ba yếu tố giảm nhẹ không đổi được điều đó: nhãn đã được review lại sau lượt xem (nên không còn đúng là những nhãn đã xem); theo tài liệu v3, cấu hình giới hạn 8 giây được chọn trên `dev` trước khi đo năm video này và 5 video này không dùng để chọn cấu hình nào khác; và quyết định duy nhất đã chịu ảnh hưởng của chúng là "giữ nguyên". Chúng giảm rủi ro, không xóa nó.

## 2. Tập `test` hiện tại

- **9 truy vấn có đáp án** trên 5 video (2, 3, 12, 13, 25) của 3 người (person_a, person_c, person_e), tất cả là hành động. **0 truy vấn vắng mặt**, nên không có độ đặc hiệu hay presence cho `test`.
- Trong 15 truy vấn v3 ban đầu, lượt review 2026-12-19 **loại 6** (v3-vi-001, 006, 007, 011, 013, 014: nhãn sai) và **sửa 5** (v3-vi-002, 004, 005, 008, 010). Chỉ 4 truy vấn giữ nguyên (003, 009, 012, 015). Tức 5/9 nhãn `test` do người review sửa, và **2/9 (v3-vi-002, v3-vi-005) còn đánh dấu `needs_recheck`** (chưa xác nhận được bằng video).
- Quy mô: 1 truy vấn bằng 11 điểm phần trăm. Khoảng tin cậy Wilson 95% của 5/9 là 27 đến 81%, của 3/9 là 12 đến 65%. Ngay cả khi hai điều kiện bất đồng 9 truy vấn một chiều và 0 chiều kia, p của McNemar chính xác là 0,0039, **không thể đạt ngưỡng Bonferroni 0,002** dùng ở RQ3. Kết quả `test` vì vậy không kiểm định được gì.
- 10 video `test` chưa từng có nhãn hay lượt đo nào (4, 5, 14, 15, 22, 23, 44, 45, 46, 47; tổng 45,4 phút). Chúng là nguồn để có một `test` mù thật nếu muốn (mục 7).

## 3. Chạy gì, một lần

Bốn điều kiện của RQ1, trong **một** lượt Kaggle T4, cùng mã, cùng nhãn đã review, `--split all` (dev và test trong cùng một báo cáo):

| Điều kiện | Truy vấn | Encoder |
|---|---|---|
| `vi` (**chính**) | tiếng Việt gốc | SigLIP2 |
| `en-machine` | bản dịch máy | SigLIP2 |
| `en-reviewed` | bản dịch có sửa (AI soạn, chưa có người xác nhận) | SigLIP2 |
| `multilingual-vi` | tiếng Việt gốc | SigLIP đa ngữ |

Cấu hình giữ nguyên như lúc đo `dev`: lấy mẫu 0,5 giây, tối đa 512 frame, detector tắt, top 5, khoảng cách tối thiểu giữa keyframe 5 giây, **không** giới hạn đỉnh temporal. Không chạy lại RQ2 (loại truy vấn) và RQ3 (biến thể) trên `test`: với 9 truy vấn các phép đó không có sức phân biệt, và chạy thêm chỉ thêm số liệu để bị chọn lọc.

Vì chạy `--split all`, báo cáo cũng có số `dev` của lượt này. **Số `dev` phải trùng số `dev` của RQ1** (cùng nhãn, cùng loại GPU: vi 24/45/11/14/42, đa ngữ 15/46/8/13/29 trên Hit@1, Hit@5, R@1 tIoU 0,5, R@5 tIoU 0,5, R@5 tIoU 0,3); `final_test_freeze record` so từng truy vấn và in số điểm lệch. Đây là phép kiểm tra môi trường chạy đúng như trước, và **được đọc trước khi đọc bất kỳ số `test` nào**. Nếu số `dev` lệch, nêu số điểm lệch và nguyên nhân khả dĩ (loại GPU, phiên bản gói trong `environment.json`) **trước** khi đọc `test`; lệch không phải lý do để chạy lại và không được dùng để chọn lọc điều kiện hay truy vấn khi báo cáo `test`.

## 4. Quy tắc (không đổi sau khi chốt)

1. **Chạy một lần.** Nếu lượt chạy dừng trước khi tạo bất kỳ báo cáo `final-*.json` nào (hết quota, mất kết nối, lỗi cài đặt, bị chặn bởi kiểm tra chốt), được chạy lại sau khi sửa nguyên nhân hạ tầng và ghi lý do vào `docs/test-results.md`; nếu cần sửa mã thì phải chốt lại và ghi lý do. **Nếu đã có bất kỳ báo cáo nào chứa số `test`, không chạy lại bất kể số ra sao.**
2. **Không chọn gì theo `test`.** Không đổi điều kiện chính, siêu tham số, ngưỡng, nhãn, bản dịch hay cách chấm sau khi thấy số `test`. Không lọc bớt điều kiện hay chỉ số khi báo cáo.
3. **Không sửa nhãn trước khi chạy** để "cho sạch": mọi nhãn dev và test dùng trong RQ1 đến RQ3 đã gắn checksum `27209185…`; đổi nhãn làm mọi báo cáo cũ không so sánh được (xem [rq1-translation-branch.md](rq1-translation-branch.md)). Hai nhãn `test` còn nghi ngờ được xử lý bằng độ nhạy (mục 5), không bằng sửa nhãn.
4. **Chốt trước khi đóng gói:** `python -m evaluation.final_test_freeze freeze` ghi checksum nhãn, bản dịch, toàn bộ mã `.py` trong `evaluation/`, `retrieval/`, `ingestion/`, `ui/`, `scripts/`, danh sách truy vấn `test` và tài liệu này. `scripts/kaggle_test.py` chỉ chạy khi có file chốt còn khớp, có cờ `--confirm-final-test-run`, có GPU và chạy đủ bốn điều kiện. Công cụ không ngăn được người cố ý chạy lại bằng cách khác, nó chỉ bảo đảm cấu hình sai hoặc chạy hai lần thì để lại dấu vết.
5. **Ghi nhận và khóa:** sau khi có kết quả, `python -m evaluation.final_test_freeze record --reports <thư mục đã giải nén>` xác minh báo cáo khớp bản chốt (split, checksum, đúng 9 truy vấn `test`, GPU) rồi đổi trạng thái thành đã chạy; sau đó chốt và kiểm tra đều từ chối.

## 5. Báo cáo gì (viết trước)

- Với mỗi điều kiện: số đúng trên 9 và khoảng Wilson 95% cho Hit@1, Hit@5, R@1 và R@5 tại tIoU 0,5, R@5 tại tIoU 0,3; mIoU top 1. Chính: `vi`.
- So sánh cặp (4 cặp như RQ1) chỉ báo **số truy vấn bất đồng hai chiều**; không diễn giải p-value (mục 2 giải thích vì sao không thể có ý nghĩa).
- **Độ nhạy đã đặt trước:** lặp lại bảng sau khi bỏ hai nhãn `needs_recheck` còn lại (v3-vi-002, v3-vi-005), còn 7 truy vấn, bằng `compare_runs --exclude-review-flag needs_recheck`. Danh sách này đã được chốt ở lượt review 2026-12-19, trước mọi số `test` của cấu hình hiện tại. Nếu hai bảng khác nhau, báo cả hai.
- Đối chiếu hướng với `dev`: nêu điều kiện nào theo cùng hay ngược hướng RQ1, bằng lời, không bằng kiểm định.
- **Không được viết:** "hệ thống đạt X% trên tập kiểm tra độc lập", "xác nhận kết quả RQ1", "không bị overfit". Được viết: "trên 9 truy vấn `test` (5 video, 3 người, đã từng được xem ở bản nhãn trước review), điều kiện chính đạt x/9 (khoảng tin cậy a đến b%)".

## 6. Cách chạy

```powershell
# 0. Môi trường và test tự động phải xanh
.venv\Scripts\python.exe -m pytest -q

# 1. Chốt (bước CUỐI trước khi đóng gói: sau đây không sửa mã, nhãn, bản dịch, kế hoạch)
.venv\Scripts\python.exe -m evaluation.final_test_freeze freeze
.venv\Scripts\python.exe -m evaluation.final_test_freeze check

# 2. Đóng gói cho Kaggle (từ chối nếu không khớp bản chốt); thêm final_test_kaggle.ipynb
.venv\Scripts\python.exe scripts\make_kaggle_bundle.py --final-test --skip-videos
```

3. Tạo phiên bản mới của Dataset mã nguồn (private) từ `artifacts/kaggle/rewind-lite-code.zip`; Dataset video giữ nguyên và phải để **Private** (video có người thật).
4. Trên Kaggle: mở `final_test_kaggle.ipynb`, bật GPU và Internet, thêm hai Dataset, chạy ba ô một lần. Ô 2 dừng với "DỪNG: ..." nghĩa là chưa có số `test`; gửi dòng đó cho người hỗ trợ trước khi chạy lại.
5. Tải `final-test-results.zip`, giải nén vào thư mục **mới và trống**, rồi `python -m evaluation.final_test_freeze record --reports <thư mục>/results-final-test`. Đọc phần tái lập dev trước.
6. Chép `final-*.json`, `compare-*`, `environment.json`, `test_freeze.json` vào `docs/benchmark-results/` (đặt tên `final-...`), chạy phép độ nhạy ở mục 5, ghi kết quả và nhật ký vào `docs/test-results.md`.

## 7. Hai phương án khác (quyết định của nhóm, không phải của công cụ)

- **Không chạy `test` cuối.** Nêu thẳng: tập `test` hiện có 9 truy vấn đã từng bị xem, không đủ để làm phép đo cuối; mọi kết luận dựa trên `dev` và là thăm dò. Đây là kết luận trung thực và ít rủi ro nhất khi bị hỏi, nhưng không có con số "ngoài mẫu" nào.
- **Gán nhãn mới trên 10 video `test` chưa từng xem** (45,4 phút, mục 2). Người gán nhãn xem video liên tục, viết truy vấn và khoảng thời gian **trước** khi có bất kỳ dự đoán nào, rồi mới chạy. Cho `test` mù thật và đủ lớn hơn 9 nếu viết khoảng 30 truy vấn; đòi hỏi thời gian của một thành viên và phải dịch/kiểm tra thêm bản dịch cho các điều kiện RQ1. Nếu chọn hướng này, kế hoạch này phải được viết lại cho nhãn mới trước khi chốt.

Phương án mặc định của tài liệu này là chạy 9 truy vấn hiện có, với đầy đủ cảnh báo ở mục 1 và 5.
