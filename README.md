# Web phân tích cảm xúc bình luận sản phẩm Tiki – Nhóm 17

Trang web demo của đồ án môn **Khai phá dữ liệu**, Khoa Công nghệ thông tin, Trường Đại học Thủy Lợi.

Đề tài: *Xây dựng hệ thống phân tích cảm xúc bình luận tiếng Việt nhằm đánh giá mức độ hài lòng của khách hàng.*

Thành viên Nhóm 17: Phạm Tiến Dũng, Lê Hồng Dương, Nguyễn Thành Dương.

**Dùng thử:** https://nhom17-phan-tich-cam-xuc.onrender.com

Lần mở đầu tiên có thể phải chờ 30–60 giây. Gói miễn phí của Render tạm dừng khi không có ai truy cập.

## Trang web làm gì

- **Dán link sản phẩm Tiki:** máy chủ lấy tối đa 500 bình luận qua API công khai của Tiki. Mỗi bình luận được phân loại **positive** (hài lòng) hoặc **negative** (không hài lòng).
- **Dán bình luận:** mỗi dòng là một bình luận. Có thể tải lên tệp `.txt` hoặc `.csv`.

Kết quả gồm:

- tỷ lệ hài lòng;
- so sánh số sao khách chấm với cảm xúc mô hình dự đoán;
- xu hướng theo tháng;
- từ khóa khách khen và chê;
- chi tiết từng bình luận, với các từ được tô màu theo mức đóng góp.

Mô hình chỉ đọc nội dung bình luận, không dùng số sao để dự đoán.

## Mô hình

Mô hình là **Multinomial Naive Bayes** cài đặt bằng Python thuần trong `train_naive_bayes.py`. Mô hình được huấn luyện trên 6.651 bình luận Shopee. Từ điển có 1.005 từ. Độ chính xác trên tập Test (2.850 mẫu) là 90,56 %.

Tệp `nb_model.txt` là mô hình đã huấn luyện sẵn. Dữ liệu, code huấn luyện và kết quả đối chiếu với Weka nằm ở repo [KPDL](https://github.com/DuongnNThanh/KPDL).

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
