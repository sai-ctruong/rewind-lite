# Mốc ngẫu nhiên: các chỉ số của hệ thống có hơn "bốc thăm" không?

Chạy ngày 2026-12-20 trên `dev` (60 truy vấn có đáp án, nhãn đã review) bằng [evaluation/random_baseline.py](../evaluation/random_baseline.py); bảng và JSON: [random-baseline-dev.md](benchmark-results/random-baseline-dev.md), [random-baseline-dev.json](benchmark-results/random-baseline-dev.json). **Không dùng `test`** (đã khóa; script từ chối).

## Cách tính

- **Đoạn thời gian:** mỗi đoạn hạng r của hệ thống được thay bằng một đoạn ngẫu nhiên **cùng độ dài** với đoạn hạng r, đặt đều ngẫu nhiên trong video. Nên mốc này chặt: một mốc dùng đoạn ngắn hơn sẽ thấp hơn.
- **Keyframe:** 5 frame ngẫu nhiên trong lưới lấy mẫu của benchmark (mỗi 0,5 giây, tối đa 512 frame mỗi video), cách nhau ít nhất 5 giây, có bù khi không đủ chỗ.
- Mỗi truy vấn mô phỏng 2000 lần (seed 0); cộng xác suất qua 60 truy vấn để ra số đúng kỳ vọng. Cột p là xác suất để một hệ thống ngẫu nhiên đạt số đúng **bằng hoặc hơn** hệ thống thật (Poisson-binomial theo xác suất từng truy vấn).

## Kết quả (hệ thống / ngẫu nhiên kỳ vọng, trên 60)

| Chỉ số | Việt (SigLIP2) | Dịch máy | Dịch có sửa | Đa ngữ |
|---|---:|---:|---:|---:|
| Hit@1 | 24 / 10,4 (p<0,001) | 21 / 10,3 (p<0,001) | 22 / 10,3 (p<0,001) | 15 / 10,3 (p=0,060) |
| Hit@5 | 45 / 34,3 (p<0,001) | 48 / 34,3 (p<0,001) | 51 / 34,3 (p<0,001) | 46 / 34,2 (p<0,001) |
| R@1 tIoU≥0,3 | 26 / 13,0 (p<0,001) | 27 / 14,0 (p<0,001) | 22 / 13,0 (p<0,001) | 15 / 11,7 (p=0,131) |
| R@1 tIoU≥0,5 | 11 / 5,1 (p=0,002) | 10 / 5,7 (p=0,023) | 11 / 5,9 (p=0,008) | 8 / 4,1 (p=0,029) |
| R@5 tIoU≥0,3 | 42 / 25,2 (p<0,001) | 37 / 26,1 (p=0,001) | 35 / 24,7 (p=0,002) | 29 / 24,0 (p=0,087) |
| R@5 tIoU≥0,5 | 14 / 10,5 (p=0,126) | 14 / 10,4 (p=0,112) | 15 / 11,2 (p=0,104) | 13 / 8,3 (p=0,049) |
| mIoU top 1 | 0,260 / 0,151 | 0,271 / 0,160 | 0,263 / 0,164 | 0,193 / 0,140 |

## Đọc kết quả

1. **Xếp hạng keyframe và đoạn top-1 hơn ngẫu nhiên rõ** với ba điều kiện SigLIP2: Hit@1 gấp khoảng 2 lần (24 so với 10,4 ở điều kiện chính), Hit@5, R@1 tIoU≥0,3 và R@5 tIoU≥0,3 đều p ≤ 0,002.
2. **Định vị chính xác (tIoU≥0,5) chỉ hơn ngẫu nhiên vừa phải ở top-1** (11 so với 5,1; p từ 0,002 đến 0,023) và **ở top-5 chưa phân biệt được khỏi ngẫu nhiên** (R@5 tIoU≥0,5: 14 so với 10,5; p khoảng 0,10 đến 0,13). Vì vậy con số "R@5 tIoU≥0,5 = 23%" không được trình bày như một thành tích: năm đoạn dài cỡ 14 giây (trung vị độ dài đoạn top-1: 13,7 giây) trong video trung vị 58 giây phủ phần lớn video.
3. **Encoder đa ngữ gần mốc ngẫu nhiên hơn** ở các chỉ số top-1 (Hit@1 p=0,060; R@1 tIoU≥0,3 p=0,131), phù hợp với việc nó thấp hơn SigLIP2 ở RQ1; ở Hit@5 và R@1 tIoU≥0,5 nó vẫn hơn ngẫu nhiên.
4. mIoU trên mốc ngẫu nhiên khoảng 0,15 đến 0,16, nên mIoU của hệ thống (0,26) chỉ hơn khoảng 0,10.

## Hạn chế

- Đây là một mốc ngẫu nhiên có điều kiện theo **độ dài đoạn của hệ thống**, không phải mọi mốc ngây thơ. Chưa có mốc "luôn đoán giữa video" hay "đoán cả video", và chưa có mốc dùng thông tin ngoài (như ước lượng độ dài đáp án từ dữ liệu huấn luyện).
- p coi 60 truy vấn là độc lập, trong khi chúng thuộc 16 video nên có tương quan: p có khuynh hướng nhỏ hơn thực tế. 24 giá trị p trong bảng không được hiệu chỉnh nhiều phép thử, nên chỉ đọc p như thước đo mô tả.
- Mốc keyframe xấp xỉ: lưới lấy mẫu dựa trên thời lượng video (0,5 giây, tối đa 512 frame), không phản ánh việc loại frame trùng của index thật (benchmark dùng ngưỡng trùng 1,0 nên thực tế gần như không loại).
- Chỉ `dev`. Mô phỏng 2000 lần cho sai số ngẫu nhiên cỡ vài phần trăm của kỳ vọng.
- `evaluation/random_baseline.py` được thêm **sau khi** chốt và chạy test cuối (2026-12-20), nên `python -m evaluation.final_test_freeze check` báo đây là "mã nguồn mới sau khi chốt". Điều này đúng như dự kiến: script chỉ đọc báo cáo `dev`, từ chối `--split test`, và không tham gia vào kết quả test nào. Các file mã đã chốt khác không đổi.

Chạy lại: `python -m evaluation.random_baseline --report <báo cáo dev> [--report ...] --simulations 2000 --seed 0 --markdown <file>`.
