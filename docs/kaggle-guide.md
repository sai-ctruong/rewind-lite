# Chạy thí nghiệm RQ1 trên Kaggle

Mục đích: chạy cả bốn điều kiện (Việt trực tiếp, dịch máy, dịch có sửa, đa ngữ) trên GPU **cùng một máy**, để so sánh công bằng. Chỉ chạy split `dev`. Split `test` không chạy ở đây.

## Vì sao chạy cả bốn điều kiện trên Kaggle, không chỉ điều kiện đa ngữ

Encoder chạy fp16 trên GPU và fp32 trên CPU (`ingestion/embed_siglip.py`). Số liệu hai nơi có thể lệch vài truy vấn (số CPU của repo lệch 1–2 truy vấn so với số GPU đã công bố). Nếu trộn một điều kiện GPU với các điều kiện CPU thì khác biệt phần cứng lẫn vào kết quả so sánh. Số đo trên CPU ở máy bạn chỉ dùng làm thử nghiệm phát triển.

## Chuẩn bị

1. **Tài khoản Kaggle.** Để bật Internet trong notebook (cần để cài gói và tải model từ Hugging Face), tài khoản thường phải xác minh số điện thoại (Settings của tài khoản, mục Phone verification).
2. **Quyền riêng tư của video.** Các video có người xuất hiện. Upload lên Kaggle là đưa lên dịch vụ bên thứ ba. Luôn đặt Dataset ở chế độ **Private**, và chỉ upload khi những người trong video đã đồng ý cho dùng cho đề tài.
3. **Hạn mức.** Kaggle cho khoảng 30 giờ GPU mỗi tuần (số này lấy từ nguồn bên thứ ba, hãy xem hạn mức hiển thị ngay trong tài khoản). Một phiên tương tác bị tính giờ ngay cả khi bạn không chạy gì, nên bấm **Stop session** khi xong.

## Bước 1: đóng gói (làm ở máy bạn)

```powershell
# chạy trong thư mục gốc của repo (thư mục chứa README.md)
.venv\Scripts\python.exe scripts\make_kaggle_bundle.py
```

Tạo bốn file trong `artifacts\kaggle\`:

| File | Nội dung |
|---|---|
| `rewind-lite-code.zip` | Mã nguồn, nhãn, bản dịch (khoảng 0,3 MB). Lấy từ thư mục làm việc, gồm cả file chưa commit. |
| `rewind-lite-videos.zip` | 62 video (khoảng 85 MB). Chạy lại lệnh trên sau khi sửa nhãn hoặc bản dịch để có gói mới. |
| `rq1_kaggle.ipynb`, `rq3_kaggle.ipynb` | Notebook 3 ô cho RQ1 và cho RQ3. |

Gói mã nguồn không chứa video, `.venv`, `artifacts`, `docs`, `tests`, file `.env`.

## Bước 2: tạo hai Dataset trên Kaggle

Làm hai lần, mỗi lần một file zip:

1. Vào kaggle.com, đăng nhập, bấm **Create** (dấu +) rồi **New Dataset**.
2. Kéo thả file zip vào ô upload.
3. Đặt tên: `rewind-lite-code` cho file mã nguồn, `rewind-lite-videos` cho file video.
4. Đặt **Visibility = Private**, rồi bấm **Create**.

Giao diện Kaggle có thể đổi tên nút. Ý chính là tạo Dataset riêng tư từ file zip. Kaggle có thể tự giải nén zip hoặc để nguyên; notebook xử lý cả hai trường hợp, bạn không cần quan tâm.

### Chạy lại sau khi review nhãn (từ 2026-12-19)

Nếu bạn đã có hai Dataset từ lần chạy trước thì **không tạo mới**:

1. Chạy lại Bước 1 với `--skip-videos` (video không đổi, không cần upload lại 85 MB):
   `.venv\Scripts\python.exe scripts\make_kaggle_bundle.py --skip-videos`
2. Mở Dataset `rewind-lite-code` trên Kaggle, chọn **New Version**, tải `rewind-lite-code.zip` mới lên và **xóa file zip cũ** trong Dataset (nếu để hai bản, notebook có thể lấy nhầm mã cũ và chạy trên nhãn cũ).
3. Trong notebook, cập nhật phần Input sang phiên bản mới nhất của `rewind-lite-code` (Kaggle có thể ghim phiên bản cũ).
4. Gói mới trỏ vào nhãn đã review (`corpus_v3_labels_single_review.json`: dev có 60 nhãn có đáp án + 11 nhãn vắng mặt) và bản dịch mới. Kết quả mới sẽ khác kết quả lần trước vì nhãn đã đổi. Lưu về repo dưới tên khác (ví dụ `rq1-kaggle-t4-reviewed-*`), đừng ghi đè kết quả cũ.
5. Trước khi chạy ô 2, thêm một ô tạm chạy `!cd /kaggle/working/rewind-lite && python scripts/kaggle_rq1.py --dry-run --only vi` và kiểm tra lệnh in ra có chứa `corpus_v3_labels_single_review.json`. Nếu thấy `corpus_v3_labels.json` thì notebook đang dùng mã cũ.

## Bước 3: tạo notebook

1. **Create** rồi **New Notebook**.
2. Menu **File** rồi **Import Notebook**, chọn `rq1_kaggle.ipynb`. (Nếu không import được, tạo notebook trống và dán nội dung 3 ô từ file đó.)
3. Ở thanh bên phải, mục **Input**, bấm **Add Input** và thêm **cả hai Dataset** vừa tạo (tab "Your Datasets").
4. Mục **Session options** (hoặc Settings):
   - **Accelerator**: chọn GPU (T4 hoặc P100, nhãn có thể là "GPU T4 x2" hay "GPU P100"). Code dùng một GPU nên loại nào cũng được.
   - **Internet**: bật **On**.

## Bước 4: chạy

Chạy lần lượt từng ô, và chờ ô trước xong mới chạy ô sau.

**Ô 1 (giải nén và cài gói).** Cuối ô phải thấy `Xong. Mã nguồn ở /kaggle/working/rewind-lite`. Các dòng cảnh báo `pip` về xung đột phụ thuộc với gói có sẵn của Kaggle là bình thường (ô không còn pin protobuf, vì Kaggle có sẵn TensorFlow cần protobuf 6.x). Chỉ dừng lại nếu có dòng `ERROR` và ô báo lỗi đỏ.

**Ô 2 (chạy thí nghiệm).** Dấu hiệu đúng, theo thứ tự:

```
Môi trường: python 3.x, torch 2.x, transformers 4.57.3, GPU: Tesla T4
Video: {'copied': 62, 'already_present': 0, 'total': 62}
== Điều kiện vi ==
    [1/16] video_6: ... frames, ...s
    ...
== vi: xong sau ...s ==
== Điều kiện en-machine ==   (nhanh, dùng lại index của vi)
== Điều kiện en-reviewed ==  (nhanh)
== Điều kiện multilingual-vi ==   (tải model 1,48 GB, dựng index mới)
Kết quả: /kaggle/working/rq1-results.zip
```

Thời gian chạy trên GPU tôi chưa đo. Điều kiện `vi` và `multilingual-vi` lâu nhất vì phải dựng index. Ba điều kiện dùng SigLIP2 chỉ dựng index một lần.

Nếu thấy `LỖI: không thấy GPU` thì Accelerator chưa bật. Nếu một điều kiện lỗi thì các điều kiện còn lại vẫn chạy tiếp, và cuối cùng script liệt kê điều kiện nào lỗi. Log từng điều kiện nằm trong `/kaggle/working/results/logs/`.

**Ô 3 (xem kết quả).** In bảng so sánh các cặp điều kiện.

**Khuyến nghị:** lần đầu chạy tương tác (từng ô) để thấy lỗi ngay. Khi mọi thứ chạy ổn, bấm **Save Version**, chọn **Save & Run All (Commit)** để có một bản chạy được lưu lại và tái lập. Chế độ này chạy nền, bạn có thể đóng trình duyệt.

## Bước 5: lấy kết quả về

1. Vào tab **Output** của notebook (hoặc phần Output của phiên bản đã Save), tải `rq1-results.zip`.
2. Giải nén vào máy bạn. Trong đó có:
   - `dev-vi.json`, `dev-en-machine.json`, `dev-en-reviewed.json`, `dev-multilingual-vi.json`: báo cáo đầy đủ từng điều kiện.
   - `compare-*.md` và `compare-*.json`: so sánh theo cặp (Việt vs dịch máy, Việt vs dịch có sửa, dịch máy vs dịch có sửa, Việt SigLIP2 vs đa ngữ).
   - `environment.json`: phiên bản gói và tên GPU. **Ghi vào báo cáo.**
   - `logs/`: log từng bước.
3. Chép các file `dev-*.json` và `compare-*.json` vào `docs\benchmark-results\` với tiền tố `rq1-kaggle-` để không ghi đè số đo CPU. Hoặc đưa file zip cho tôi, tôi sẽ cập nhật tài liệu `docs/rq1-translation-branch.md`.

## Chạy thí nghiệm RQ3 (tiền xử lý tiếng Việt)

Thiết kế và giả thuyết: [rq3-vi-preprocessing.md](rq3-vi-preprocessing.md). RQ3 chạy **8 điều kiện** (2 encoder x 4 dạng truy vấn: câu gốc, NFD, bỏ dấu, tách từ) trong một lượt, trên cùng GPU và cùng file nhãn. Dùng lại hai Dataset đã có; không cần cài underthesea trên Kaggle vì biến thể đã được tính sẵn trong gói mã nguồn.

1. Đóng gói lại (video không đổi): `.venv\Scripts\python.exe scripts\make_kaggle_bundle.py --skip-videos`. Lệnh này tạo thêm `rq3_kaggle.ipynb`.
2. Mở Dataset `rewind-lite-code`, chọn **New Version**, tải `rewind-lite-code.zip` mới và **xóa file zip cũ**. Gói cũ không có `scripts/kaggle_rq3.py` và file biến thể, nên chạy sẽ báo lỗi.
3. Tạo notebook mới từ `rq3_kaggle.ipynb` (Bước 3), thêm cả hai Dataset ở phiên bản mới nhất, bật GPU và Internet.
4. Chạy ô 1. Trước khi chạy ô 2, thêm một ô tạm: `!cd /kaggle/working/rewind-lite && python scripts/kaggle_rq3.py --dry-run --only vi,vi-nfd,multilingual-vi-seg`. Phải thấy các lệnh chứa `corpus_v3_labels_single_review.json`; riêng `vi-nfd` và `multilingual-vi-seg` phải chứa `--query-variant` và `corpus_v3_queries_vi_variants.json`. Không thấy thì notebook đang dùng mã cũ.
5. Chạy ô 2. Dấu hiệu đúng: `== Điều kiện vi ==`, `vi-nfd`, `vi-nodiac`, `vi-seg` (nhanh, dùng lại index SigLIP2), rồi `multilingual-vi` và ba biến thể của nó (dựng index một lần), cuối cùng `Kết quả: /kaggle/working/rq3-results.zip`.
6. Thêm một ô tạm để tự kiểm tra rằng cả 8 báo cáo được tạo bởi mã và nhãn mới (dán nguyên văn, rồi chạy):

```python
import json, pathlib
for p in sorted(pathlib.Path("/kaggle/working/results-rq3").glob("dev-*.json")):
    d = json.loads(p.read_text(encoding="utf-8")); c = d["config"]["query_condition"]
    print(f"{p.stem:26s} variant={c.get('variant')!s:6s} n_changed={c.get('n_changed_vs_original')!s:>4} "
          f"device={d['config']['device']} labels={d['input_sha256']['labels'][:8]} n={d['n_positive']}+{d['n_absent']}")
```

   Dòng đúng phải có `device=cuda`, `labels=27209185` (nếu thấy `a6d8d504` là đang dùng mã nhãn cũ), `n=60+11`, và `n_changed` là 80 (nfd, nodiac) hoặc 78 (seg) ở sáu điều kiện biến thể, `None` ở hai điều kiện gốc. Lưu ý: `multilingual-vi-nfd` vẫn có `n_changed=80` (chữ đã đổi) dù tokenizer đa ngữ cho kết quả như câu gốc.
7. Tải `rq3-results.zip` từ tab **Output**. Trong đó có 8 file `dev-*.json`, 6 cặp `compare-*.md` và `compare-*.json` (mỗi biến thể so với câu gốc cùng encoder), `environment.json` và `logs/`. Lưu về `docs\benchmark-results\` với tiền tố `rq3-kaggle-t4-`, hoặc đưa file zip cho tôi để điền vào `docs/rq3-vi-preprocessing.md`.

Kết quả RQ3 nằm ở thư mục `results-rq3` và file `rq3-results.zip`, tách khỏi RQ1 (`results`, `rq1-results.zip`) nên chạy hai thí nghiệm trong cùng một phiên không ghi đè nhau. **Đừng so báo cáo RQ3 với báo cáo RQ1 ngày 19/12** bằng `compare_runs`: file nhãn đã được cập nhật ghi chú phương pháp sau lần chạy đó, nên checksum khác và công cụ sẽ từ chối (xem lưu ý ở đầu `docs/rq1-translation-branch.md`). Vì vậy RQ3 chạy lại cả hai điều kiện gốc.

Lỗi thường gặp riêng của RQ3:

| Triệu chứng | Nguyên nhân | Cách xử lý |
|---|---|---|
| `can't open file '.../scripts/kaggle_rq3.py'` | Notebook đang dùng gói mã cũ | Xóa file zip cũ trong Dataset, tạo version mới, chọn lại version mới nhất ở mục Input |
| `FileNotFoundError ... corpus_v3_queries_vi_variants.json` | Cùng nguyên nhân (gói cũ) | Như trên |
| `StaleVariantError ... nhãn tiếng Việt đã đổi` | File biến thể và nhãn trong gói không khớp (đã đổi nhãn mà chưa chạy lại `build`) | Ở máy local: `python -m evaluation.vi_preprocess check`; sửa theo thông báo rồi đóng gói lại |
| `error: --query-variant chỉ dùng với --query-source vi` | Sửa lệnh bằng tay | Không sửa lệnh trong script |
| Điều kiện `multilingual-vi*` lỗi, các điều kiện SigLIP2 xong | Tải model 1,48 GB lỗi hoặc Internet tắt | Xem `/kaggle/working/results-rq3/logs/multilingual-vi.log`, bật Internet rồi chạy lại ô 2 (index đã dựng được dùng lại) |
| `labels=a6d8d504` trong ô kiểm tra | Mã nhãn cũ | Như dòng đầu |

## Test cuối (không phải việc của hướng dẫn này)

Notebook RQ1 và RQ3 chỉ chạy `dev`. Lần chạy `test` cuối dùng notebook riêng (`final_test_kaggle.ipynb`, chỉ được tạo bằng `make_kaggle_bundle.py --final-test` sau khi đã chốt cấu hình), chạy đúng một lần, và có quy tắc riêng: xem [test-run-plan.md](test-run-plan.md). Đừng tự chạy `scripts/kaggle_test.py` ngoài quy trình đó.

## Cách đọc kết quả và điều không được kết luận

- p dưới 0,05 mới đáng kể là khác biệt. p lớn hơn nghĩa là **chưa phân biệt được**, không phải hai hướng như nhau.
- 64 truy vấn `dev` thuộc ít video và ít người nên có tương quan. Bảng so sánh có 5 chỉ số, nhiều phép so sánh cùng lúc, nên một p sát ngưỡng không phải bằng chứng đủ mạnh.
- Bản dịch có sửa hiện do AI soạn, chưa có thành viên xác nhận (xem `docs/rq1-translation-branch.md`). Đừng viết đó là bản người sửa.
- So sánh Việt SigLIP2 với đa ngữ là so sánh **hai mô hình khác nhau** (khác cả encoder ảnh), không chỉ so xử lý ngôn ngữ.
- `test` đã chạy đúng một lần (2026-12-20) và bị khóa; số liệu chỉ để mô tả: xem [test-results.md](test-results.md).

## Xử lý lỗi thường gặp

| Triệu chứng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| `Không thấy mã nguồn: bấm Add Input...` | Chưa thêm Dataset mã nguồn vào notebook | Bước 3.3, thêm `rewind-lite-code` |
| `thiếu N video trong ['/kaggle/input', ...]` | Chưa thêm Dataset video, hoặc upload chưa xong | Thêm `rewind-lite-videos`, kiểm tra Dataset có đủ 62 file |
| `checksum không khớp manifest` | Video đã bị thay đổi (cắt, nén lại) so với bản gốc | Upload lại đúng các file gốc |
| `LỖI: không thấy GPU` | Accelerator đang tắt | Session options, chọn GPU, khởi động lại phiên |
| `VersionError: Detected mismatched Protobuf Gencode/Runtime major versions ... tensorflow` | Kaggle có sẵn TensorFlow cần protobuf 6.x; `transformers` tự nạp TensorFlow và sập khi protobuf bị đổi sang bản cũ | Đã sửa trong bản mới: ô setup không pin protobuf và script đặt `USE_TORCH=1 USE_TF=0`. Nếu đang dùng gói cũ, sửa ô 2 thành `!cd /kaggle/working/rewind-lite && USE_TORCH=1 USE_TF=0 python scripts/kaggle_rq1.py` rồi chạy lại. Không cần upload lại gì |
| Lỗi khi `pip install` hoặc khi tải model | Internet đang tắt | Bật Internet On (có thể cần xác minh điện thoại) |
| Điều kiện `multilingual-vi` lỗi, các điều kiện khác xong | Encoder đa ngữ chưa từng chạy qua harness này | Mở `results/logs/multilingual-vi.log`, gửi cho tôi 30 dòng cuối |
| `CUDA out of memory` | GPU đang bị tiến trình khác chiếm | Restart session rồi chạy lại. Index đã dựng được dùng lại, nên chạy lại nhanh |
| Phiên bị ngắt giữa chừng | Hết thời gian phiên hoặc hết quota | Chạy lại ô 2. Index đã dựng vẫn còn trong phiên, và `Save & Run All` thì chạy lại từ đầu |
| `UnicodeEncodeError` | Hiếm gặp, đầu ra không phải UTF-8 | Script đã tự chuyển UTF-8; nếu vẫn lỗi, gửi log |

## Những gì đã và chưa được kiểm chứng

Đã kiểm tra ở máy này: script chạy trọn vẹn bằng CPU và cho kết quả **trùng hệt** các lần đo trước; gói mã nguồn giải nén ra thư mục sạch vẫn nạp được mọi module; ô setup xử lý cả hai trường hợp Dataset (Kaggle tự giải nén, hoặc để nguyên file zip); bộ xử lý văn bản của model đa ngữ nhận tiếng Việt có dấu đúng; có test tự động cho phần này.

Đã chạy thật trên Kaggle (Tesla T4, Python 3.13.16, torch 2.11.0+cu130): RQ1 (19/12, báo cáo `rq1-kaggle-t4-*`) và RQ3 (20/12, báo cáo `rq3-kaggle-t4-*`, 8 điều kiện trong một lượt, không có dòng lỗi trong log). Encoder đa ngữ (trọng số 1,48 GB) chạy được qua harness benchmark. Trong lượt RQ3, điều kiện đầu của mỗi encoder (dựng index và truy vấn) mất 79 giây với SigLIP2 và 65 giây với đa ngữ; mỗi điều kiện sau dùng lại index nên chỉ 27 đến 29 giây.

**Chưa kiểm tra:** độ lặp lại giữa các phiên hoặc giữa các loại GPU khác nhau (mỗi điều kiện mới chạy một lần). Riêng số `dev` của lượt `test` cuối trùng RQ1 tuyệt đối (0/60 truy vấn lệch ở cả 4 điều kiện) trên cùng loại GPU và môi trường.
