# -*- coding: utf-8 -*-
"""
WEB DEMO - Phân tích cảm xúc bình luận sản phẩm Tiki bằng Multinomial Naive Bayes (Python thuần)
Nhóm 17 - Trường Đại học Thủy Lợi

Chạy:  python web_server.py      rồi mở http://localhost:8000
Yêu cầu: đã chạy train_naive_bayes.py để có tệp nb_model.txt
Chỉ dùng thư viện chuẩn của Python (http.server, urllib, json) - không cần cài thêm gì.
"""

import json
import os
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from train_naive_bayes import PureNaiveBayesClassifier, tokenize_pure, MODEL_PATH

# Chạy được từ bất kỳ thư mục nào: luôn tìm nb_model.txt và web/index.html cạnh tệp này
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Trên máy cá nhân: chạy ở 127.0.0.1:8000.
# Khi triển khai lên Render (hoặc dịch vụ tương tự), nền tảng cấp biến môi trường PORT
# -> mở cổng đó trên 0.0.0.0 để người ngoài truy cập được.
PORT = int(os.environ.get("PORT", 8000))
HOST = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
MAX_PAGES = 25            # tối đa 25 trang x 20 = 500 bình luận / sản phẩm
PAGE_SIZE = 20            # API Tiki chỉ cho tối đa 20 bình luận / trang
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")

MODEL = PureNaiveBayesClassifier.load(MODEL_PATH)
# Độ "nghiêng" của từng từ: > 0 nghiêng về negative, < 0 nghiêng về positive
LEAN = {w: MODEL.word_log_probs["negative"][w] - MODEL.word_log_probs["positive"][w] for w in MODEL.vocab}
# Hư từ chỉ bị ẩn khỏi bảng "Từ khóa nổi bật" cho dễ đọc - KHÔNG ảnh hưởng tới mô hình
STOPWORDS_DISPLAY = set("""có thì mà là khi bị không ko k kh cũng nhưng của cho với được dc đc này đã rồi lại
nên vì thấy mình mk mik lắm quá rất hơi chưa chỉ nữa ra vào lên đi như hay còn vẫn sẽ đó nó thế gì
nào cái con các những một hai và hoặc thôi luôn ạ nhé nha nhá ơi à ư hết từ trong ngoài về lúc""".split())


# ---------------------------------------------------------------------------
# Lấy dữ liệu từ Tiki
# ---------------------------------------------------------------------------
def http_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def parse_tiki_url(text):
    """Trả về (product_id, spid) từ link Tiki dạng ...-p123456.html?spid=789 (hoặc chỉ nhập số id)."""
    text = text.strip()
    if text.isdigit():
        return text, None
    m = re.search(r"-p(\d+)\.html", text) or re.search(r"/p/(\d+)", text) or re.search(r"product_id=(\d+)", text)
    if not m:
        return None, None
    qs = urllib.parse.parse_qs(urllib.parse.urlparse(text).query)
    spid = qs.get("spid", [None])[0]
    return m.group(1), spid


def fetch_tiki(product_id, spid):
    info = {}
    try:
        p = http_json(f"https://tiki.vn/api/v2/products/{product_id}")
        info = {"name": p.get("name"), "thumbnail": p.get("thumbnail_url"),
                "rating_average": p.get("rating_average"), "review_count": p.get("review_count"),
                "url": "https://tiki.vn/" + (p.get("url_path") or "")}
    except Exception:
        pass

    reviews, total = [], 0
    for page in range(1, MAX_PAGES + 1):
        q = {"limit": PAGE_SIZE, "page": page, "product_id": product_id,
             "sort": "score|desc,id|desc,stars|all"}
        if spid:
            q["spid"] = spid
        try:
            d = http_json("https://tiki.vn/api/v2/reviews?" + urllib.parse.urlencode(q))
        except Exception:
            if reviews:          # lỗi giữa chừng: giữ lại các trang đã lấy được
                break
            raise
        total = d.get("paging", {}).get("total", total)
        for r in d.get("data", []):
            reviews.append({
                "text": (r.get("content") or "").strip(),
                "title": (r.get("title") or "").strip(),
                "stars": r.get("rating"),
                "date": datetime.fromtimestamp(r["created_at"]).strftime("%Y-%m-%d") if r.get("created_at") else None,
            })
        if page >= d.get("paging", {}).get("last_page", 1):
            break
        time.sleep(0.15)          # lịch sự với máy chủ Tiki
    info["total_reviews_api"] = total
    return info, reviews


# Tiki chặn truy cập từ máy chủ đặt ở nước ngoài (VD: Render ở Singapore -> HTTP 403).
# Vì vậy bình luận của các sản phẩm mẫu được lấy sẵn (luu_du_lieu_mau.py) và lưu trong thư mục samples/.
SAMPLES_DIR = "samples"
BLOCKED_MSG = ("Tiki chặn truy cập từ máy chủ đặt ở nước ngoài nên bản web công khai không lấy trực tiếp "
               "được bình luận của sản phẩm này. Hãy bấm một trong các sản phẩm mẫu bên dưới, hoặc copy "
               "bình luận sang tab \"Dán bình luận\". (Khi chạy web_server.py trên máy cá nhân ở Việt Nam "
               "thì dán link Tiki bất kỳ đều được.)")


def load_sample(product_id):
    path = os.path.join(SAMPLES_DIR, f"{product_id}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Phân tích bằng mô hình Naive Bayes thuần
# ---------------------------------------------------------------------------
def analyze(reviews):
    results = []
    for r in reviews:
        # chuẩn hóa NFC: một số bình luận dùng dấu tổ hợp rời, nếu không chuẩn hóa sẽ không khớp từ điển V
        text = unicodedata.normalize("NFC", r.get("text") or "").strip()
        item = dict(r, text=text)
        if not text:
            item["status"] = "empty"          # chỉ chấm sao, không viết nội dung
            results.append(item)
            continue
        tokens = tokenize_pure(text)
        matched = [t for t in tokens if t in MODEL.vocab]
        if not matched:
            item["status"] = "oov"            # không có từ nào trong từ điển V
            results.append(item)
            continue
        probs = MODEL.predict_proba_single(text)
        item["status"] = "ok"
        item["label"] = "positive" if probs["positive"] >= probs["negative"] else "negative"
        item["p_pos"] = round(probs["positive"], 4)
        # từ khóa và mức đóng góp để tô màu trên giao diện
        item["words"] = {t: round(LEAN[t], 3) for t in set(matched)}
        results.append(item)

    ok = [x for x in results if x["status"] == "ok"]
    neg = [x for x in ok if x["label"] == "negative"]
    pos = [x for x in ok if x["label"] == "positive"]

    def top_words(group, sign, k=15):
        cnt = {}
        for x in group:
            for w, lean in x["words"].items():
                if lean * sign >= 1.0 and w not in STOPWORDS_DISPLAY and not w.isdigit():
                    cnt[w] = cnt.get(w, 0) + 1
        # xếp theo (số bình luận chứa từ) x (độ phân biệt của từ)
        return sorted(cnt.items(), key=lambda kv: (-kv[1] * abs(LEAN[kv[0]]), kv[0]))[:k]

    by_star = {str(s): {"positive": 0, "negative": 0} for s in range(1, 6)}
    by_month = {}
    for x in ok:
        if x.get("stars") in (1, 2, 3, 4, 5):
            by_star[str(x["stars"])][x["label"]] += 1
        if x.get("date"):
            m = x["date"][:7]
            by_month.setdefault(m, {"positive": 0, "negative": 0})[x["label"]] += 1

    mismatch = [x for x in ok if x.get("stars") and
                ((x["stars"] >= 4 and x["label"] == "negative") or (x["stars"] <= 2 and x["label"] == "positive"))]

    return {
        "summary": {
            "fetched": len(results),
            "empty": sum(1 for x in results if x["status"] == "empty"),
            "oov": sum(1 for x in results if x["status"] == "oov"),
            "analyzed": len(ok), "positive": len(pos), "negative": len(neg),
            "satisfaction": round(len(pos) / len(ok) * 100, 1) if ok else None,
            "mismatch": len(mismatch),
        },
        "by_star": by_star,
        "by_month": dict(sorted(by_month.items())),
        "top_negative_words": top_words(neg, +1),
        "top_positive_words": top_words(pos, -1),
        "reviews": results,
    }


# ---------------------------------------------------------------------------
# Máy chủ HTTP
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        # Bỏ phần ?... mà Zalo/Facebook tự gắn vào link (VD: /?zarsrc=30, /?fbclid=...)
        path = urllib.parse.urlparse(self.path).path
        if path in ("", "/", "/index.html"):
            with open("web/index.html", "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        else:
            self._send(404, {"error": "Not found"})

    def do_POST(self):
        try:
            self._handle_post()
        except Exception as e:                       # luôn trả JSON để giao diện báo lỗi rõ ràng
            self._send(500, {"error": f"Lỗi máy chủ: {e}"})

    def _handle_post(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except Exception:
            return self._send(400, {"error": "Dữ liệu gửi lên không hợp lệ"})

        path = urllib.parse.urlparse(self.path).path
        if path == "/api/tiki":
            pid, spid = parse_tiki_url(req.get("url", ""))
            if not pid:
                return self._send(400, {"error": "Không nhận ra link Tiki. Link cần có dạng ...-p123456.html?spid=..."})
            snapshot = None
            try:
                info, reviews = fetch_tiki(pid, spid)
            except Exception as e:
                sample = load_sample(pid)
                if not sample:
                    msg = BLOCKED_MSG if "403" in str(e) else f"Không lấy được bình luận từ Tiki: {e}"
                    return self._send(502, {"error": msg})
                info, reviews, snapshot = sample["product"], sample["reviews"], sample["fetched_at"]
            if not reviews:
                return self._send(200, {"product": info, "error": "Sản phẩm này chưa có bình luận nào."})
            result = analyze(reviews)
            result["product"] = info
            result["snapshot"] = snapshot      # None = lấy trực tiếp; có giá trị = dùng dữ liệu lấy sẵn
            return self._send(200, result)

        if path == "/api/text":
            lines = [l.strip() for l in req.get("text", "").split("\n") if l.strip()]
            if not lines:
                return self._send(400, {"error": "Hãy dán ít nhất một bình luận (mỗi dòng một bình luận)."})
            result = analyze([{"text": l, "stars": None, "date": None} for l in lines])
            result["product"] = {"name": "Bình luận nhập thủ công"}
            return self._send(200, result)

        self._send(404, {"error": "Not found"})

    def log_message(self, fmt, *args):
        print("[web]", fmt % args)


if __name__ == "__main__":
    print(f"Đã nạp mô hình: |V| = {len(MODEL.vocab)} từ")
    print(f"Mở trình duyệt tại: http://localhost:{PORT}   (Ctrl+C để dừng)", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
