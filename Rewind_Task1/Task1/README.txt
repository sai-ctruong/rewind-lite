Rewind – Task 1. Từ thư mục đã giải nén, mở PowerShell và chạy python fixed_window.py (Python 3.10+, chỉ dùng thư viện chuẩn). Để vẽ lại biểu đồ, chạy python -m pip install matplotlib rồi python chart.py.

Nguồn tại https://github.com/sai-ctruong/rewind-lite/tree/5f951e9
input/report.json = docs/benchmark-results/rq1-kaggle-t4-reviewed-dev-vi.json
input/manifest.json = data/annotations/corpus_v2_manifest.json
Chỉ dùng 60 câu Dev có đáp án, biết video nguồn, SigLIP2 tiếng Việt, tắt YOLO. Dùng nhãn time_windows trong báo cáo gốc. Không chạy lại encoder.

5.12. So sánh Rewind với cửa sổ cố định
Với mỗi khung trong năm kết quả đầu, nhóm đặt một cửa sổ dài 3, 5 hoặc 10 giây quanh timestamp. Nếu vượt biên, dịch cửa sổ vào video để giữ độ dài. Nếu video ngắn hơn cửa sổ, lấy cả video. Giữ thứ hạng của nhánh tìm hình đã áp dụng khoảng cách tối thiểu 5 giây và lấy bù. Không áp dụng thêm NMS cho cửa sổ cố định. Rewind dùng các đoạn sau Temporal NMS do nhánh tìm đoạn trả về. Mỗi câu đúng khi có ít nhất một đoạn trong K hạng đầu đạt tIoU ≥ 0,5 với một nhãn. mIoU là trung bình tIoU của đoạn hạng nhất so với nhãn khớp nhất.

Rewind và cửa sổ 10 giây cùng đạt R@1 là 11/60. Rewind có mIoU hạng nhất 0,260 so với 0,253. Ở R@5, cửa sổ 10 giây đạt 28/60, Rewind đạt 14/60. Do số đoạn khác nhau (300 và 257), nhóm chấm lại mỗi câu với số hạng bằng số đoạn ít hơn giữa hai bên. Cửa sổ 10 giây còn đúng 25/60, Rewind vẫn đúng 14/60. Phép đo bổ sung này dùng 257 đoạn mỗi phương pháp và không phải R@5 tiêu chuẩn.

Hai nhánh khác cả tâm, số đoạn, lọc và xếp hạng. Để tách tác động của biên, cần lưu peak_timestamp trước NMS ở retrieval/temporal.py và so sánh các cách đặt biên trên cùng đỉnh, giữ điểm, quy tắc NMS và K cố định. Không dùng kết quả Dev làm đánh giá Test độc lập.
