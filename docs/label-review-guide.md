# Hướng dẫn review nhãn (dành cho thành viên nhóm)

Toàn bộ nhãn hiện tại do Codex soạn và tự review, chưa ai kiểm tra độc lập. Việc của các bạn là xem video thật và xác nhận hoặc sửa từng nhãn. Mỗi nhãn được **hai người** review **độc lập** để đo độ đồng thuận, nên **đừng bàn với nhau trước khi nộp file**.

## 1. Mở file của mình

Mỗi người có một file `artifacts/review/review_<tên>.csv` (60 dòng). Mở bằng Excel hoặc Google Sheets. Video nằm ở `data/videos/corpus_v2/`, cột `video_file` cho biết tên file. Mở video bằng VLC hoặc Windows Media Player và tua tới mốc trong cột `windows` (đơn vị: giây).

Các cột **không sửa**: `query_id` đến `suggested_types`, `reviewer`. Bốn cột bạn điền: `verdict`, `query_types`, `fixed_query`, `fixed_windows` (và `note` nếu muốn).

## 2. Với mỗi dòng, điền `verdict`

| Giá trị | Khi nào dùng |
|---|---|
| `OK` | Câu mô tả đúng với video và khoảng thời gian `windows` bao trùm đúng sự kiện. |
| `SUA` | Sự kiện có thật nhưng câu mô tả sai chi tiết hoặc khoảng thời gian lệch. Điền `fixed_query` và/hoặc `fixed_windows`. |
| `SAI` | Sự kiện không xảy ra trong video, hoặc nhãn không cứu được. Dòng sẽ bị loại. |

**Dòng `kind = absent`** là câu hỏi mà video **không** có cảnh đó. `OK` nghĩa là bạn xem cả video và xác nhận cảnh đó **không** xuất hiện. `SAI` nghĩa là cảnh đó có xuất hiện. Muốn xác nhận vắng mặt phải xem cả video, không chỉ xem lướt.

Cách xem để kết luận đáng tin: xem trọn khoảng `windows` cộng khoảng 5 giây trước và sau. Với sự kiện lặp lại (uống nước, cầm cốc), kiểm tra xem có lần nào khác ngoài khoảng đã ghi mà chưa được liệt kê không.

## 3. Điền `query_types`

Đánh dấu câu truy vấn có thuộc các loại sau không (phục vụ RQ2). Có thể chọn nhiều loại, ngăn cách bằng dấu `;`.

| Mã | Loại | Ví dụ |
|---|---|---|
| `T` | Có yếu tố thời gian: thứ tự, "rồi", "sau khi", "ở cuối đoạn" | Người phụ nữ nâng cốc lên uống **rồi** đặt xuống |
| `K` | Có quan hệ không gian: "cạnh", "bên trái", "trên", "phía trước" | Chiếc cốc nằm **cạnh** hộp ngũ cốc |
| `N` | Nhiều thực thể: câu nói về từ hai người hoặc vật trở lên và quan hệ giữa chúng | Người đàn ông bước tới **cạnh người phụ nữ** |
| `0` | Không loại nào ở trên | Người phụ nữ áo đỏ uống nước |

Cột `suggested_types` là **gợi ý tự động** theo từ khóa, thường sai (ví dụ "bằng hai tay" bị gợi ý là nhiều thực thể). Hãy tự quyết định, bắt buộc điền (kể cả `0`) cho mọi dòng có `verdict` là `OK` hoặc `SUA`.

## 4. Định dạng khi sửa

- `fixed_windows`: `[26, 29]` hoặc nhiều khoảng `[28, 35]; [132, 147]`. Đơn vị giây, dùng **dấu chấm** cho số lẻ (`[26.5, 29]`). Không viết `26-29` vì Excel biến thành ngày tháng.
- Để trống `fixed_query` hoặc `fixed_windows` nếu không sửa phần đó. Khi chọn `SUA` phải sửa ít nhất một trong hai.
- Câu sửa vẫn là tiếng Việt tự nhiên, mô tả đúng điều nhìn thấy, không nhắc tới mốc thời gian.
- Lưu file dưới dạng **CSV UTF-8** (Excel: Save As, chọn "CSV UTF-8"), giữ nguyên tên file và thư mục `artifacts/review/`. Dấu phẩy hay chấm phẩy làm phân cách đều được.

## 5. Sau khi cả ba người nộp file (người phụ trách chạy)

```powershell
.venv\Scripts\python.exe -m evaluation.label_review merge --reviewed-at 2026-12-20
```

Lệnh in ra độ đồng thuận (tỉ lệ đồng ý và hệ số kappa cho `verdict` và từng loại truy vấn), số nhãn giữ lại, số nhãn bị loại và số nhãn xung đột. Nó tạo:

- `data/annotations/corpus_v3_labels_reviewed.json` và `corpus_v3_absent_reviewed.json`: nhãn đã review. File gốc không bị ghi đè.
- `artifacts/review/conflicts.csv`: các nhãn hai người bất đồng.
- `artifacts/review/agreement.json`: số liệu đồng thuận để đưa vào báo cáo.

Nhãn chưa đủ hai review hoặc còn xung đột **không** được đưa vào file kết quả.

**Giải quyết xung đột:** cả nhóm xem lại từng dòng trong `conflicts.csv`, điền các cột `final_verdict`, `final_types` (và `final_query`, `final_windows` nếu `SUA`), rồi chạy lại:

```powershell
.venv\Scripts\python.exe -m evaluation.label_review merge --reviewed-at 2026-12-20 --resolutions artifacts\review\conflicts.csv
```

File quyết định không bao giờ bị ghi đè. Phần xung đột còn lại (nếu có) nằm ở `conflicts_remaining.csv`. Nếu lỡ chạy `merge` mà quên `--resolutions`, file đã điền được đổi tên thành `conflicts.da-dien-<giờ>.csv` và bạn dùng file đó làm `--resolutions`.

## 6. Điều cần ghi trong báo cáo

- Mỗi nhãn do hai thành viên review độc lập, nhãn bất đồng được cả nhóm thống nhất.
- Số liệu từ `agreement.json`. Kappa của từng loại truy vấn cho biết loại nào khó gán nhất.
- Số nhãn bị loại hoặc bị sửa so với bản Codex soạn (file nhãn mới lưu giá trị gốc ở `original_query` và `original_time_windows`).
