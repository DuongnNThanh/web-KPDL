# -*- coding: utf-8 -*-
"""
Lấy sẵn bình luận của các sản phẩm mẫu trên Tiki và lưu vào thư mục samples/.

Tiki chặn truy cập từ máy chủ ở nước ngoài, nên bản web đặt trên Render không tự lấy được bình luận.
Chạy script này trên máy ở Việt Nam để cập nhật dữ liệu mẫu, rồi đẩy thư mục samples/ lên GitHub:
    python luu_du_lieu_mau.py
"""

import json
import os
from datetime import datetime

from web_server import SAMPLES_DIR, fetch_tiki, parse_tiki_url

# Phải trùng với 3 nút "Thử nhanh" trong web/index.html
SAMPLE_URLS = [
    "https://tiki.vn/kem-chong-nang-p55613571.html?spid=55613577",
    "https://tiki.vn/sua-rua-mat-tri-mun-senka-perfect-whip-acne-care-100g-p33785195.html?spid=44894558",
    "https://tiki.vn/tai-nghe-bluetooth-khong-day-nhet-tai-chong-on-cao-cap-v5-0-chinh-hang-dung-cho-iphone-samsung-oppo-vivo-huawei-xiaomi-tai-nghe-khong-day-hang-chinh-hang-vinbuy-p248492611.html?spid=248492613",
]


def main():
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    for url in SAMPLE_URLS:
        pid, spid = parse_tiki_url(url)
        info, reviews = fetch_tiki(pid, spid)
        path = os.path.join(SAMPLES_DIR, f"{pid}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"fetched_at": today, "product": info, "reviews": reviews}, f, ensure_ascii=False)
        print(f"{path}: {len(reviews)} bình luận - {info.get('name')}")


if __name__ == "__main__":
    main()
