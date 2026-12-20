# Rewind Lite

**Định vị khoảnh khắc trong video bằng truy vấn tiếng Việt, zero-shot.** Đây là mã nguồn và tài liệu của tiểu luận chuyên ngành Artificial Intelligence. Đầu vào là video MP4 cục bộ và một câu mô tả tiếng Việt; đầu ra là các keyframe (có `video_id`, timestamp, hạng, điểm cosine) và các đoạn thời gian `[t_start, t_end]` xấp xỉ. Hệ thống **không huấn luyện mô hình nào**: dùng SigLIP2 và SigLIP đa ngữ pretrained, rồi tìm theo từng frame và gom thành đoạn.

SigLIP/SigLIP2, PyTorch, OpenCV, Faiss và underthesea (chỉ cho RQ3) là thành phần bên ngoài. Phần của nhóm: đường index/tìm kiếm Lite có manifest và cache, tìm toàn kho, gom đoạn thời gian, bộ nhãn và công cụ review, các benchmark có kiểm tra checksum, ba thí nghiệm RQ1 đến RQ3, API và giao diện web. Các module Agent, VQA, OCR/ASR và image search của Rewind gốc vẫn nằm trong repo nhưng không thuộc đường Lite.

## Trạng thái đề tài (đến 2026-12-20)

| Hạng mục | Trạng thái | Chi tiết |
|---|---|---|
| Hệ thống: CLI, web, tìm toàn kho, tìm đoạn thời gian | Chạy được | [mục Cài đặt](#cài-đặt-trên-windows-powershell) |
| Dữ liệu | 62 video tự quay (138,7 phút, người thật: để **Private**), chia theo nhóm người 42 `dev` / 20 `test`. **69 truy vấn có đáp án** (60 `dev` + 9 `test`) và 11 truy vấn vắng mặt (`dev`) | [corpus v2](docs/corpus-v2-evaluation.md), [review nhãn](docs/label-review-guide.md) |
| RQ1: dịch Việt→Anh hay mã hóa trực tiếp | Xong trên `dev` | [rq1](docs/rq1-translation-branch.md) |
| RQ2: yếu ở loại truy vấn nào | Xong ở mức mô tả, trên `dev` | [rq2](docs/rq2-query-types.md) |
| RQ3: tiền xử lý tiếng Việt | Xong trên `dev` | [rq3](docs/rq3-vi-preprocessing.md) |
| `test` cuối | **Đã chạy đúng một lần (2026-12-20)** trên 9 truy vấn đã từng bị xem ở bản nhãn trước review: số mô tả, **không phải kiểm tra độc lập** | [test-results](docs/test-results.md), [test-run-plan](docs/test-run-plan.md) |
| Moment-DETR/VSLNet, Charades-STA/ActivityNet (đề cương nêu) | **Chưa làm** | Phạm vi đã thu hẹp về hệ thống zero-shot trên video tự quay; việc này cần giảng viên hướng dẫn đồng ý, chưa có xác nhận ghi trong repo |

Mọi kết quả RQ1 đến RQ3 là **thăm dò trên `dev`**: nhãn do AI soạn rồi một thành viên xem lại (review một người, không có kappa giữa người với người); bản dịch "có sửa" do AI soạn, chưa có người xác nhận; 60 truy vấn từ 16 video nên các truy vấn cùng video có tương quan; mỗi điều kiện chạy một lần trên GPU Tesla T4 (Kaggle).

## Kết quả chính (dev, nhãn đã review, 60 truy vấn)

Số truy vấn đúng trên 60 (RQ1, bốn điều kiện chạy cùng một máy). Chi tiết, kiểm định cặp và phân tích độ nhạy: [rq1](docs/rq1-translation-branch.md).

| Điều kiện | Hit@1 | Hit@5 | R@5, tIoU≥0,3 | mIoU |
|---|---:|---:|---:|---:|
| Việt trực tiếp, SigLIP2 | 24 | 45 | 42 | 0,260 |
| Dịch máy → SigLIP2 | 21 | 48 | 37 | 0,271 |
| Dịch có sửa (AI nháp) → SigLIP2 | 22 | 51 | 35 | 0,263 |
| Việt trực tiếp, SigLIP đa ngữ | 15 | 46 | 29 | 0,193 |

- **RQ1:** dịch so với trực tiếp **chưa phân biệt được** (không phép thử nào p<0,05, hướng không nhất quán). SigLIP đa ngữ thấp hơn SigLIP2 ở hai chỉ số (p danh nghĩa 0,035 và 0,015), không qua ngưỡng Bonferroni; hai mô hình khác nhau cả encoder ảnh nên không suy ra "mã hóa đa ngữ trực tiếp kém hơn dịch".
- **RQ2:** Hit@5 gần như không phụ thuộc loại truy vấn. Nhóm có yếu tố thời gian ("sau khi", "rồi"; 8 truy vấn) có mIoU thấp nhất (0,160 so với 0,260 toàn bộ), phù hợp giả thuyết nhưng nhóm nhỏ và lẫn với độ dài cửa sổ đáp án, nên **chưa kết luận được**.
- **RQ3:** Unicode phân rã (NFD) làm SigLIP2 kém hẳn (Hit@1 24→6, p=0,0003, qua ngưỡng Bonferroni), còn encoder đa ngữ không đổi (tokenizer tự chuẩn hóa; phép kiểm soát cho kết quả giống hệt). **Tách từ underthesea không giúp**, và làm Hit@1 của SigLIP2 giảm 24→13 (p=0,001; khi bỏ 10 nhãn nghi ngờ p=0,004, chỉ còn mức "gợi ý"), trái với giả thuyết trong đề cương. Bỏ dấu: chưa phân biệt được (chiều không nhất quán). Phạm vi: chuỗi có dấu `_` đưa vào hai encoder subword không huấn luyện trên văn bản tách từ.

- **So với ngẫu nhiên** ([random-baseline](docs/random-baseline.md), `dev`): Hit@1 của điều kiện chính 24 so với khoảng 10 của đoạn/frame ngẫu nhiên cùng hình dạng (p<0,001), nhưng **R@5 tIoU≥0,5 (14 so với khoảng 10,5; p≈0,13) chưa phân biệt được khỏi ngẫu nhiên**; đừng trình bày chỉ số này như thành tích. Encoder đa ngữ gần mốc ngẫu nhiên hơn (Hit@1 p=0,06).
- **Test cuối (9 truy vấn):** điều kiện chính đạt Hit@1 3/9 (khoảng tin cậy 12–65%), Hit@5 6/9 (35–88%), mIoU 0,252, cùng mức với `dev` trong phạm vi sai số rất rộng. Bốn điều kiện chênh nhau tối đa 1 truy vấn ở các chỉ số đếm, nên không phân biệt được. Số dev của lượt này trùng RQ1 tuyệt đối (0/60 truy vấn lệch ở cả 4 điều kiện). Chi tiết và cảnh báo: [test-results](docs/test-results.md).

**Không được suy ra từ các số trên:** kết luận về độ chính xác trên dữ liệu mới, hay xếp hạng chắc chắn giữa các hướng. Các giới hạn đầy đủ nằm ở cuối từng tài liệu RQ.

## Kiến trúc

```mermaid
flowchart LR
    A[MP4 cục bộ] --> B[OpenCV lấy mẫu frame]
    B --> C[Histogram và semantic dedup]
    C --> D[SigLIP2 image embedding]
    D --> E[Faiss index + timestamp]
    E --> F[Manifest và index lưu cục bộ]
    Q[Truy vấn tiếng Việt] --> T[SigLIP2 text embedding]
    T --> S[Cosine Top-K]
    F --> S
    S --> G[Smoothing, peak, NMS: đoạn thời gian]
    S --> U[Flask Lite API]
    G --> U
    U --> V[Thumbnail + timeline + video seek]
```

CLI và UI mặc định dùng **một** encoder `google/siglip2-base-patch16-256` tại revision `6328738b83b563ff8396fdb87f8ce130a7b60d74`. CLI và benchmark T06 dùng lấy mẫu mỗi 1 giây, lọc trùng histogram 0.985 và semantic dedup 0.97; CLI mặc định tối đa 64 frame. Web và các benchmark corpus v2/v3 lấy mẫu mỗi 0,5 giây, tối đa 512 frame **trải đều trên toàn bộ video**, ngưỡng histogram và semantic đều 1.0 (chỉ gộp frame thực sự trùng); video dài tự tăng bước lấy mẫu, và chỉ mục web tạo bằng cấu hình cũ cần xây lại. Text tiếng Việt được đưa nguyên văn vào processor với `padding=max_length`, `max_length=64`, `truncation=True`. Vector chuẩn hóa L2; điểm dense là cosine. Với chỉ mục nhỏ, retriever dùng tìm kiếm exact; cấu hình Faiss HNSW được lưu trong manifest. [Chi tiết T03](docs/rewind-lite-task-03-environment.md), [hợp đồng core T04](docs/rewind-lite-task-04-core.md).

Encoder thứ hai, `google/siglip-base-patch16-256-multilingual` (revision `8952a4eafcde3cb7ab46b1dd629b33f8784ca9c6`), chỉ dùng làm điều kiện so sánh trong RQ1 và RQ3.

## Cài đặt trên Windows PowerShell

Cần Windows, Python **3.11**, `uv`; GPU NVIDIA với driver tương thích CUDA 12.1 cho đường GPU. Môi trường CPU chạy được test và CLI với `--device cpu` nhưng không chứng minh hiệu năng GPU, và dựng index lần đầu rất chậm (khoảng 24 phút cho 16 video `dev`). `requirements-gpu.txt` pin các gói model chính; phiên bản thực của từng lần index được lưu ở `manifest.json`.

```powershell
cd <thu-muc-rewind-lite>
$env:UV_CACHE_DIR = "$PWD\artifacts\uv-cache"
uv python install 3.11.15 --install-dir "$PWD\artifacts\python"
uv venv --python "$PWD\artifacts\python\cpython-3.11.15-windows-x86_64-none\python.exe" .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-gpu.txt
uv pip check --python .venv\Scripts\python.exe
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
.venv\Scripts\python.exe -m pytest -q
```

Nếu đã có Python 3.11, tạo `.venv` từ interpreter đó và giữ nguyên lệnh `uv pip install`. Lần đầu cần tải model; đặt `HF_HOME` để chọn cache, hoặc để mặc định trong `artifacts/hf-cache/`. Không thêm cache, model hay video vào Git.

Log môi trường đã kiểm thử ban đầu (T03): Python 3.11.15, PyTorch 2.5.1+cu121, Transformers 4.57.3, NumPy 1.26.4, Faiss CPU 1.15.1, OpenCV headless 4.11.0.86, Flask 3.1.3, GPU RTX 3060 Laptop. Các thí nghiệm RQ1 đến RQ3 chạy trên Kaggle (Tesla T4, Python 3.13.16, torch 2.11.0+cu130; [log môi trường](docs/benchmark-results/rq3-kaggle-t4-environment.json)). Đây là log, không phải yêu cầu phần cứng tối thiểu.

## Index và tìm kiếm bằng CLI

Đặt video MP4 ở đường dẫn cục bộ (video **không** nằm trong Git). Lần đầu lệnh tạo index, các lần sau dùng lại nếu checksum video, model và sampling khớp. Đổi cấu hình thì thêm `--rebuild`.

```powershell
.venv\Scripts\python.exe -m scripts.lite_search video-test.mp4 "người đang đi bộ" --index-dir artifacts\indexes\video-test --every 1 --max-frames 64 --top-k 5 --device cuda
```

Thay `--device cuda` bằng `--device cpu` khi không có CUDA. `manifest.json` và `last-run.json` nằm trong thư mục index. Index dùng pickle cục bộ: chỉ nạp artifact do chính bạn tạo.

## Web demo và API

```powershell
.venv\Scripts\python.exe -m ui.lite_app
```

Mở `http://127.0.0.1:5000/`. Tải MP4 lên hoặc chọn video có sẵn trong `data/videos/`; sau khi index xong, nhập truy vấn tiếng Việt, xem tối đa 5 thumbnail và chọn để tua video. Temporal Search hiển thị timeline các đoạn `[t_start, t_end]`; chọn đoạn để phát từ đầu và dừng ở cuối. Chế độ **Toàn bộ video có chỉ mục · Khung hình** tìm trên mọi video đã lập chỉ mục bằng một truy vấn và mở đúng video tại mốc tương ứng. Server chỉ lắng nghe `127.0.0.1`. Với video dài, bước lấy mẫu tự tăng nên sự kiện ngắn hơn bước này có thể bị bỏ sót. [Chất lượng tìm kiếm web](docs/lite-search-quality.md), [tìm toàn kho](docs/corpus-wide-search.md), [hợp đồng HTTP T07](docs/rewind-lite-task-07-api.md), [UI T08](docs/rewind-lite-task-08-ui.md).

## Chạy lại các thí nghiệm

Các thí nghiệm RQ chạy trên GPU Kaggle để mọi điều kiện của một phép so sánh dùng cùng một máy; hướng dẫn từng bước: [kaggle-guide](docs/kaggle-guide.md).

```powershell
# Kiểm tra dữ liệu (nhãn đã review) và đóng gói cho Kaggle
.venv\Scripts\python.exe -m evaluation.dataset --manifest data\annotations\corpus_v2_manifest.json --labels data\annotations\corpus_v3_labels_single_review.json --root . --every 1
.venv\Scripts\python.exe scripts\make_kaggle_bundle.py        # -> artifacts\kaggle\ (code, video, notebook RQ1 và RQ3)

# Chạy thử không tốn GPU: in các lệnh sẽ chạy
.venv\Scripts\python.exe scripts\kaggle_rq1.py --dry-run
.venv\Scripts\python.exe scripts\kaggle_rq3.py --dry-run

# RQ2 (cần file loại truy vấn đã có người xác nhận), RQ3 (biến thể có kiểm tra lỗi thời)
.venv\Scripts\python.exe -m evaluation.rq2_run --reviewer "<tên người review>"
.venv\Scripts\python.exe -m evaluation.vi_preprocess check
```

So sánh hai báo cáo bất kỳ: `python -m evaluation.compare_runs A.json B.json --split dev` (từ chối nếu hai báo cáo dùng nhãn hoặc manifest khác nhau). Mỗi `rq*-kaggle-t4-*` trong [docs/benchmark-results](docs/benchmark-results) là báo cáo gốc của một điều kiện, có cấu hình, checksum đầu vào và dự đoán từng truy vấn.

**`test` đã chạy đúng một lần** theo [kế hoạch](docs/test-run-plan.md) và đã bị khóa (`data/annotations/test_freeze.json`, `status: RUN_RECORDED`): `evaluation.final_test_freeze` từ chối chốt hay kiểm tra lại, và `scripts/kaggle_test.py` từ chối chạy. Tập `test` chỉ có 9 truy vấn có đáp án và đã từng bị xem ở bản nhãn trước review, nên [kết quả](docs/test-results.md) là số mô tả chứ không phải phép kiểm chứng độc lập.

## Phase 2 — định vị khoảng thời gian có bằng chứng vật thể

Phase 2 mở rộng từ điểm thời gian sang khoảng `[t_start, t_end)`, với module YOLO tùy chọn:

```mermaid
flowchart TD
    Video[Video MP4] --> Ingest[Keyframe và embedding]
    QueryVI[Truy vấn tiếng Việt] --> TextEmbed[SigLIP2 text embedding]
    Ingest & TextEmbed --> FrameSim[Điểm tương đồng theo thời gian]
    FrameSim --> TemporalProposal[P03: smoothing và đề xuất đoạn]
    TemporalProposal --> E1[E1: đoạn chỉ từ điểm văn bản-ảnh]
    E1 --> CandidateFrames[Chỉ frame ứng viên]
    CandidateFrames --> YOLO[P04: YOLO pretrained nhẹ, cache SHA-256]
    E1 & YOLO --> Rerank[P05: rerank theo vật thể]
    Rerank --> E2[E2: đoạn sau rerank]
```

- **P01** hợp đồng `TemporalMoment` `[t_start, t_end)`. **P02** (`evaluation/temporal_metrics.py`): tIoU, Recall@1/5 tại tIoU 0,3 và 0,5, mIoU. **P03** (`retrieval/temporal.py`): smoothing, chọn đỉnh, gộp có nhận biết khoảng trống, NMS. **P04** (`retrieval/detector.py`): YOLO pretrained nhẹ, chỉ chạy trên frame ứng viên. **P05** (`retrieval/object_reranker.py`): từ khóa tiếng Việt sang lớp COCO, rerank có lưu provenance. **P06**: quyết định không làm bước xác minh hành động ([ghi chú](docs/phase2-p06-action-verification.md)). **P07** (`evaluation/temporal_benchmark.py`, `evaluation/error_analysis.py`): ablation E0/E1/E2 và phân loại lỗi. **P08**: UI Temporal Search; YOLO tắt mặc định, UI không hiển thị bbox.
- Điểm sau rerank là điểm xếp hạng, không phải xác suất. Kết quả của phần này **không** nằm trong các bảng RQ ở trên: RQ1 đến RQ3 chạy với detector tắt.

Ba điều không được tuyên bố: (1) phát hiện bounding box `person` và `bottle` **không** chứng minh hành động "lấy chai" hay "uống nước" (hệ thống luôn ghi `action_verified=False`); (2) hành động ngắn hơn bước lấy mẫu có thể bị bỏ sót; (3) ranh giới `[t_start, t_end]` là xấp xỉ theo chuỗi frame đã lấy mẫu, không phải ranh giới chính xác từng khung hình.

## Lịch sử các lần đo (không dùng làm kết quả chính)

Các bảng dưới đây có trước đợt review nhãn ngày 2026-12-19, dùng nhãn do một tác giả soạn (Codex) hoặc dữ liệu khác; **không so được số tuyệt đối** với bảng RQ ở trên.

- **T06**: tập 5 video cũ, 57 nhãn do Codex review bằng khung hình; E1 SigLIP2, E2 SigLIP đa ngữ, E3 RRF. Dev (43 truy vấn): Hit@1 24, 29, 29; Hit@5 33, 37, 36. Test (14 truy vấn): Hit@1 12, 10, 11; Hit@5 13, 13, 14. So sánh cặp chưa có khác biệt ý nghĩa thống kê. [Báo cáo T06](docs/rewind-lite-task-06-benchmark.md), [JSON](docs/benchmark-results/t06.json).
- **Corpus v2 baseline**: 84 nhãn trên 62 video chưa review bởi người ([báo cáo](docs/corpus-v2-baseline.md)); nhãn `test` v2 sau đó đã bị thay.
- **Corpus v3, temporal**: giới hạn đỉnh 8 giây tăng R@5 tIoU≥0,5 trên `dev` (14→21/64) nhưng trên `test` (15 truy vấn, chưa review) làm R@1 giảm 1→0 và mIoU giảm; web giữ thuật toán cũ ([báo cáo](docs/corpus-v3-temporal-evaluation.md)).
- **Tìm toàn kho**, 64 truy vấn `dev` trên 62 video: chẩn đoán nội bộ có nhãn chưa hoàn chỉnh ([báo cáo](docs/corpus-global-benchmark.md)).

Thông tin phát hành và kịch bản demo: [task-09](docs/rewind-lite-task-09-release.md).

## Xử lý lỗi thường gặp

- **`DATA_BLOCKED`:** thiếu video, nhãn có reviewer hoặc split độc lập theo [T05](docs/rewind-lite-task-05-dataset.md); không sửa nhãn theo kết quả tìm kiếm.
- **`torch.cuda.is_available() == False`:** kiểm tra đúng `.venv`, bản PyTorch CUDA và driver; có thể chạy `--device cpu` nhưng phải ghi rõ đó là CPU (fp32 trên CPU và fp16 trên GPU có thể lệch vài truy vấn, nên không trộn hai nơi trong một phép so sánh).
- **Model chưa có trong cache:** lần đầu cho phép tải; nếu chạy offline, chuẩn bị snapshot trước rồi đặt `HF_HUB_OFFLINE=1`.
- **Index hết hạn hoặc không tương thích:** kiểm tra checksum, model revision và `--every`/`--max-frames`; dùng `--rebuild` để tạo lại.
- **`compare_runs` từ chối so sánh:** hai báo cáo dùng file nhãn, nhãn vắng mặt hoặc manifest khác nhau (checksum khác). Đây là kiểm tra có chủ đích; chạy lại cả hai điều kiện trên cùng một nhãn.
- **Upload lỗi:** dùng MP4 đọc được bằng OpenCV và nhỏ hơn giới hạn 512 MiB mặc định của UI.
- **Kaggle:** xem bảng lỗi trong [kaggle-guide](docs/kaggle-guide.md).

## Tài liệu

| Tài liệu | Nội dung |
|---|---|
| [rq1](docs/rq1-translation-branch.md), [rq2](docs/rq2-query-types.md), [rq3](docs/rq3-vi-preprocessing.md) | Ba câu hỏi nghiên cứu: thiết kế, kết quả, hạn chế |
| [random-baseline](docs/random-baseline.md) | Mốc ngẫu nhiên để đọc các chỉ số (chỉ `dev`) |
| [test-run-plan](docs/test-run-plan.md), [test-results](docs/test-results.md) | Kế hoạch (đã khóa) và kết quả, nhật ký của lần chạy `test` cuối |
| [kaggle-guide](docs/kaggle-guide.md) | Chạy thí nghiệm trên Kaggle từng bước |
| [label-review-guide](docs/label-review-guide.md) | Cách review nhãn |
| [corpus-v2-evaluation](docs/corpus-v2-evaluation.md), [corpus-v3-temporal-evaluation](docs/corpus-v3-temporal-evaluation.md) | Bộ dữ liệu 62 video và các phép đo trước đợt review |
| `docs/rewind-lite-task-01…09` | Tài liệu từng giai đoạn T01 đến T09 (audit, giao thức, môi trường, core, dữ liệu, benchmark, API, UI, phát hành) |
