# Web phân tích cảm xúc bình luận sản phẩm Tiki – Nhóm 17

Trang web demo của đồ án môn **Khai phá dữ liệu**, Khoa Công nghệ thông tin, Trường Đại học Thủy Lợi.

Đề tài: *Xây dựng hệ thống phân tích cảm xúc bình luận tiếng Việt nhằm đánh giá mức độ hài lòng của khách hàng.*

Thành viên Nhóm 17: Phạm Tiến Dũng, Lê Hồng Dương, Nguyễn Thành Dương.

**Dùng thử:** https://nhom17-phan-tich-cam-xuc.onrender.com

Lần mở đầu tiên có thể phải chờ 30–60 giây. Gói miễn phí của Render tạm dừng khi không có ai truy cập.

## Trang web làm gì

- **Dán link sản phẩm Tiki:** máy chủ lấy tối đa 500 bình luận qua API công khai của Tiki. Mỗi bình luận được phân loại theo 3 mức độ trực quan: **Hài lòng (Positive)**, **Hỗn hợp / Trung tính (Mixed)** và **Chưa hài lòng (Negative)**.
- **Dán bình luận:** mỗi dòng là một bình luận. Có thể tải lên tệp `.txt` hoặc `.csv`.

Kết quả gồm:

- tỷ lệ hài lòng tổng thể với bộ chọn trực tiếp 4 mô hình thuần Python: **SMO Nâng cao – Bigram TF-IDF (94,00%, mặc định)**, **SMO Unigram chuẩn Weka (92,28%)**, **Multinomial Naive Bayes (90,56%)** và **J48 – Cây quyết định C4.5 (82,84%)**;
- **Phân tích cảm xúc theo khía cạnh (ABSA — 5 khía cạnh)**: Chất lượng sản phẩm, Giao hàng & Vận chuyển, Đóng gói & Bao bì, Giá cả, Dịch vụ & Tư vấn Shop (bóc tách theo từng mệnh đề, tích hợp tách từ sạch emoji và bộ luật xử lý phủ định tiếng Việt);
- so sánh số sao khách chấm với cảm xúc mô hình dự đoán;
- xu hướng theo tháng;
- từ khóa khách khen và chê;
- chi tiết từng bình luận, với các từ được tô màu theo mức đóng góp và nhãn cảm xúc từng khía cạnh.

Mô hình chỉ đọc nội dung bình luận, không dùng số sao để dự đoán.

## Mô hình

Hệ thống hỗ trợ song song 4 mô hình thuần Python (không phụ thuộc thư viện ngoài khi triển khai lên Render):

- **SMO Nâng cao – Bigram (1–2 gram) TF-IDF** (`smo_bigram_model.txt` nạp qua `PureBigramSMOClassifier`): 12.000 đặc trưng 1–2 gram TF-IDF, độ chính xác Test **94,00 %** (`ROC = 0,9857`).
- **SMO – Linear SVM Unigram** (`smo_model.txt` nạp qua `PureSMOClassifier`): 1.358 từ, độ chính xác Test **92,28 %**.
- **Multinomial Naive Bayes** (`train_naive_bayes.py` → `nb_model.txt`): 1.005 từ, độ chính xác Test **90,56 %**.
- **J48 – Cây quyết định C4.5** (`j48_model.txt` nạp qua `PureJ48Classifier`): 911 nút / 456 nút lá, độ chính xác Test **82,84 %**.
- **ABSA 5 khía cạnh & Xử lý phủ định** (`absa_analyzer.py`): tách từ sạch emoji (`[a-z0-9à-ỹđ]+`), trích xuất 5 khía cạnh, phân tách mệnh đề tương phản (`nhưng`, `tuy nhiên`, `mỗi tội`…), đảo cực phủ định tiếng Việt (`chưa tốt`, `không cẩn thận`…), bảo vệ phủ định kép (`không bị móp méo`, `không kích ứng`…) và phân bậc 3 mức cảm xúc.

Dữ liệu, code huấn luyện và kết quả đối chiếu 3 thuật toán (Naive Bayes, J48, SMO) nằm ở repo [KPDL](https://github.com/DuongnNThanh/KPDL).

## Chạy trên máy

Chỉ cần Python 3.8 trở lên, không phải cài thêm thư viện nào.

```bash
python web_server.py
```

Sau đó mở http://localhost:8000.

## Triển khai

Repo có sẵn tệp `render.yaml` để triển khai lên [Render](https://render.com) bằng gói miễn phí. Khi chạy trên Render, máy chủ tự nhận cổng từ biến môi trường `PORT`.

### Vì sao có thư mục `samples/`

Tiki chặn truy cập từ máy chủ đặt ở nước ngoài, nên bản web trên Render nhận lỗi `HTTP 403` khi lấy bình luận.

- **3 sản phẩm mẫu:** bình luận đã được lấy sẵn bằng `luu_du_lieu_mau.py` trên máy ở Việt Nam và lưu trong `samples/`. Khi Tiki chặn, máy chủ phân tích bản lưu này. Trang web ghi rõ ngày lấy dữ liệu.
- **Link khác:** trang báo không lấy được bình luận. Người dùng có thể copy bình luận sang tab "Dán bình luận".

Khi chạy `web_server.py` trên máy cá nhân ở Việt Nam thì dán link Tiki bất kỳ đều được.

Cập nhật dữ liệu mẫu:

```bash
python luu_du_lieu_mau.py
git add samples && git commit -m "Cập nhật dữ liệu mẫu" && git push
```
