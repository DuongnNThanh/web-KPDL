# -*- coding: utf-8 -*-
"""
Module mở rộng cho toàn dự án (Python thuần - không dùng thư viện ngoài):
  1. PureSMOClassifier: Nạp mô hình SVM tuyến tính (smo_model.txt) đã huấn luyện
     và dự đoán cảm xúc + xác suất hiệu chuẩn Platt trong O(|tokens|).
  2. AspectBasedSentimentAnalyzer (ABSA): Nhận diện 5 khía cạnh Shopee/Tiki,
     phân tách mệnh đề theo liên từ tương phản tiếng Việt và dự đoán cảm xúc
     riêng rẽ cho từng khía cạnh trong bình luận.
"""

import math
import re

DELIMITERS = set(" \r\n\t.,;:'\"()?!")
TOKEN_RE = re.compile(r"[a-z0-9à-ỹđ]+")


def tokenize_pure(text):
    """Tách từ tiếng Việt sạch dấu câu & emoji dính liền chữ (vd: 'đẹp👍' -> 'đẹp')."""
    return TOKEN_RE.findall(text.lower())


class PureSMOClassifier:
    """Bộ phân lớp Linear SVM (SMO + MaxAbsScaler + Platt Scaling) bằng Python thuần."""

    def __init__(self):
        self.bias = 0.0
        self.platt_a = 1.0
        self.platt_c = 0.0
        self.weights = {}
        self.vocab = {}

    @classmethod
    def load(cls, path="smo_model.txt"):
        m = cls()
        with open(path, "r", encoding="utf-8") as f:
            for line in f.read().split("\n"):
                if not line:
                    continue
                parts = line.split("\t")
                if parts[0] == "META":
                    m.bias = float(parts[1])
                    m.platt_a = float(parts[2])
                    m.platt_c = float(parts[3])
                elif parts[0] == "W":
                    w = parts[1]
                    m.vocab[w] = len(m.vocab)
                    m.weights[w] = float(parts[2])
        return m

    def decision_score(self, review):
        score = self.bias
        for t in tokenize_pure(review):
            if t in self.weights:
                score += self.weights[t]
        return score

    def predict_proba_single(self, review):
        s = self.decision_score(review)
        z = self.platt_a * s + self.platt_c
        if z >= 0:
            ez = math.exp(-z)
            p_pos = 1.0 / (1.0 + ez)
        else:
            ez = math.exp(z)
            p_pos = ez / (1.0 + ez)
        return {"positive": p_pos, "negative": 1.0 - p_pos}

    def predict_single(self, review):
        return "positive" if self.decision_score(review) >= 0.0 else "negative"


class PureBigramSMOClassifier:
    """Bộ phân lớp nâng cao Linear SVM Bigram (1-2 gram) TF-IDF + Platt Scaling bằng Python thuần."""

    def __init__(self):
        self.bias = 0.0
        self.platt_a = 1.0
        self.platt_c = 0.0
        self.idf = {}
        self.weights = {}
        self.vocab = {}

    @classmethod
    def load(cls, path="smo_bigram_model.txt"):
        m = cls()
        with open(path, "r", encoding="utf-8") as f:
            for line in f.read().split("\n"):
                if not line:
                    continue
                parts = line.split("\t")
                if parts[0] == "META":
                    m.bias = float(parts[1])
                    m.platt_a = float(parts[2])
                    m.platt_c = float(parts[3])
                elif parts[0] == "F":
                    term = parts[1]
                    m.vocab[term] = len(m.vocab)
                    m.idf[term] = float(parts[2])
                    m.weights[term] = float(parts[3])
        return m

    def decision_score(self, review):
        toks = tokenize_pure(review)
        counts = {}
        n = len(toks)
        for i, t in enumerate(toks):
            if t in self.idf:
                counts[t] = counts.get(t, 0) + 1
            if i + 1 < n:
                bg = t + " " + toks[i + 1]
                if bg in self.idf:
                    counts[bg] = counts.get(bg, 0) + 1
        norm_sq = 0.0
        dot = 0.0
        for term, cnt in counts.items():
            tfidf = (1.0 + math.log(cnt)) * self.idf[term]
            norm_sq += tfidf * tfidf
            dot += tfidf * self.weights[term]
        return self.bias + (dot / math.sqrt(norm_sq) if norm_sq > 0.0 else 0.0)

    def predict_proba_single(self, review):
        s = self.decision_score(review)
        z = self.platt_a * s + self.platt_c
        if z >= 0:
            p_pos = 1.0 / (1.0 + math.exp(-z))
        else:
            ez = math.exp(z)
            p_pos = ez / (1.0 + ez)
        return {"positive": p_pos, "negative": 1.0 - p_pos}

    def predict_single(self, review):
        return "positive" if self.decision_score(review) >= 0.0 else "negative"


class PureJ48Classifier:
    """Bộ phân lớp cây quyết định J48 (C4.5) nạp từ j48_model.txt bằng Python thuần."""

    def __init__(self):
        self.nodes = {}
        self.vocab = {}
        self.n_nodes = 0
        self.n_leaves = 0
        self.max_depth = 0

    @classmethod
    def load(cls, path="j48_model.txt"):
        m = cls()
        with open(path, "r", encoding="utf-8") as f:
            for line in f.read().split("\n"):
                if not line:
                    continue
                parts = line.split("\t")
                tag = parts[0]
                if tag == "META":
                    m.n_nodes = int(parts[1])
                    m.n_leaves = int(parts[2])
                    m.max_depth = int(parts[3])
                elif tag == "VOCAB":
                    w = parts[1]
                    m.vocab[w] = len(m.vocab)
                elif tag == "NODE":
                    m.nodes[int(parts[1])] = (
                        parts[2],
                        float(parts[3]),
                        int(parts[4]),
                        int(parts[5]),
                        float(parts[6]),
                        float(parts[7]),
                    )
        return m

    def _traverse(self, review):
        counts = {}
        for t in tokenize_pure(review):
            if t in self.vocab:
                counts[t] = counts.get(t, 0) + 1
        nid = 0
        while True:
            feat_word, thresh, left, right, neg_c, pos_c = self.nodes[nid]
            if feat_word == "__LEAF__":
                tot = neg_c + pos_c
                p_pos = pos_c / tot if tot > 0 else 0.5
                return nid, p_pos, neg_c, pos_c
            nid = left if counts.get(feat_word, 0) <= thresh else right

    def predict_proba_single(self, review):
        _, p_pos, _, _ = self._traverse(review)
        return {"positive": p_pos, "negative": 1.0 - p_pos}

    def predict_single(self, review):
        _, p_pos, _, _ = self._traverse(review)
        return "positive" if p_pos > 0.5 else "negative"

    def predict_with_leaf(self, review):
        nid, p_pos, neg_c, pos_c = self._traverse(review)
        lbl = "positive" if p_pos > 0.5 else "negative"
        return lbl, p_pos, nid, int(round(neg_c)), int(round(pos_c))


# ---------------------------------------------------------------------------
# Bộ 5 khía cạnh nghiệp vụ chuẩn hóa cho bình luận TMĐT tiếng Việt
# ---------------------------------------------------------------------------
ASPECT_LEXICON = {
    "Chất lượng sản phẩm": [
        "chất lượng", "chat luong", "đúng với mô tả", "dung voi mo ta", "đúng mô tả", "dung mo ta",
        "mùi hương", "mui huong", "hương thơm", "huong thom", "hương vị", "huong vi",
        "thơm", "thom", "công dụng", "cong dung", "hiệu quả", "hieu qua",
        "chính hãng", "chinh hang", "hàng giả", "hang gia", "hàng nhái", "hang nhai", "fake", "pha ke",
        "chất liệu", "chat lieu", "màu sắc", "mau sac", "kích ứng", "kich ung", "dị ứng", "di ung",
        "hết hạn", "het han", "cận date", "can date", "hạn sử dụng", "han su dung", "hsd",
        "hư hỏng", "hu hong", "bị hỏng", "bi hong", "bị lỗi", "bi loi", "hàng lỗi", "hang loi",
        "lợi ích", "loi ich", "sản phẩm", "san pham", "hàng tốt", "hang tot", "dùng tốt", "dung tot",
        "dùng ổn", "dung on", "dùng ok", "dung ok", "dùng được", "dung duoc", "dùng bình thường", "dùng chán", "dùng tệ",
        "xài tốt", "xai tot", "xài ổn", "xai on", "xài ok", "xai ok", "xài được", "xai duoc",
        "dùng thích", "xài thích", "ngon", "mềm mịn", "dịu nhẹ", "rất tốt", "rat tot",
        "hàng chuẩn", "hang chuan", "hàng xịn", "hang xin", "hàng ok",
        "kém chất lượng", "kem chat luong", "hàng đểu", "hang deu", "không đúng mô tả", "khong dung mo ta",
        "sử dụng", "su dung", "cấp ẩm", "dưỡng ẩm", "làm sạch", "tẩy trang", "sữa rửa mặt", "kem chống nắng",
        "âm thanh", "pin", "kết nối", "chống ồn", "bền", "nghe rõ", "rè"
    ],
    "Giao hàng & Vận chuyển": [
        "giao hàng", "giao hang", "vận chuyển", "van chuyen", "ship", "shiper", "shipper",
        "giao nhanh", "giao chậm", "giao cham", "giao lâu", "giao lau", "giao trễ", "giao tre",
        "giao siêu nhanh", "giao cực nhanh", "giao rất nhanh", "giao hơi chậm", "giao hơi lâu", "giao quá chậm", "giao quá lâu",
        "ship nhanh", "ship chậm", "ship cham", "ship lâu", "ship lau", "ship trễ",
        "giao tới", "giao toi", "nhận hàng", "nhan hang", "nhận được hàng", "nhan duoc hang",
        "bưu tá", "buu ta", "đơn vị vận chuyển", "don vi van chuyen", "hỏa tốc", "hoa toc",
        "giao đúng hẹn", "giao dung hen", "đợi hàng", "chờ hàng", "chờ lâu", "đặt lâu",
        "thời gian giao", "nhanh chóng", "chuyển phát", "giao sớm"
    ],
    "Đóng gói & Bao bì": [
        "đóng gói", "dong goi", "đóng hàng", "dong hang", "bao bì", "bao bi", "mẫu mã", "mau ma",
        "chống sốc", "chong soc", "bọc xốp", "boc xop", "quấn xốp", "bọc kỹ", "bọc kĩ", "gói kỹ", "gói kĩ",
        "gói cẩn thận", "đóng cẩn thận", "chỉn chu", "chỉnh chu", "gói đẹp", "hộp đẹp", "hộp xấu", "hộp rách", "hộp nát",
        "gói ẩu", "goi au", "đóng ẩu", "dong au", "bọc ẩu", "boc au", "bọc sơ", "bọc lỏng", "gói sơ", "đóng sơ",
        "hộp móp", "móp méo", "mop meo", "bị móp", "bi mop", "bị vỡ", "bi vo", "bị bể", "bi be",
        "chai vỡ", "lọ vỡ", "bị đổ", "bi do", "bị chảy", "bi chay", "bị tràn", "bi tran",
        "bị rách", "bi rach", "rò rỉ", "ro ri", "sơ sài", "so sai", "cẩn thận", "can than",
        "chắc chắn", "chac chan", "nguyên seal", "tem niêm phong", "vỏ hộp", "vo hop", "hộp bị",
        "nát bét", "bị nát", "tuột nắp", "vỡ nắp", "nứt", "bọc hàng", "gói hàng"
    ],
    "Giá cả": [
        "giá cả", "gia ca", "giá thành", "gia thanh", "giá rẻ", "gia re", "giá tốt", "gia tot",
        "giá hợp lý", "gia hop ly", "giá phải chăng", "giá ok", "giá ổn", "giá bình thường", "giá đẹp", "giá mềm", "giá bình dân", "giá sinh viên",
        "giá cao", "giá đắt", "giá mắc", "giá chát", "gia chat", "đắt quá", "mắc quá", "rẻ quá", "hơi chát", "quá chát", "đắt đỏ",
        "tầm giá", "tam gia", "đáng tiền", "dang tien", "đáng mua", "xứng đáng", "xung dang",
        "phí tiền", "phi tien", "tốn tiền", "ton tien", "tiếc tiền", "tiec tien", "mất tiền",
        "rất rẻ", "siêu rẻ", "hơi đắt", "quá đắt", "hơi mắc", "quá mắc", "rẻ hơn",
        "săn sale", "san sale", "flash sale", "voucher", "khuyến mãi", "khuyen mai",
        "ưu đãi", "uu dai", "phí ship", "phi ship", "freeship", "giảm giá", "giam gia", "hời",
        "giá tiền", "gia tien", "giá này", "gia nay", "mức giá", "muc gia", "giá bán", "gia ban",
        "giá hơi", "giá quá", "giá siêu", "giá cực", "rẻ", "đắt", "mắc"
    ],
    "Dịch vụ & Tư vấn Shop": [
        "shop", "chủ shop", "chu shop", "nhân viên", "nhan vien", "tư vấn", "tu van", "dịch vụ", "dich vu",
        "nhiệt tình", "nhiet tinh", "thân thiện", "than thien", "chu đáo", "chu dao", "có tâm", "dễ thương",
        "rep tin", "rep nhanh", "trả lời", "tra loi", "phản hồi", "phan hoi", "thái độ", "thai do",
        "đổi trả", "doi tra", "hoàn tiền", "hoan tien", "trả hàng", "tra hang", "bảo hành", "bao hanh",
        "tặng quà", "tang qua", "quà tặng", "qua tang", "tặng kèm", "tang kem", "thiếu quà", "quà kèm",
        "giao thiếu", "giao thieu", "giao nhầm", "giao nham", "giao sai", "giao sai",
        "thiếu hàng", "thieu hang", "nhầm hàng", "nham hang", "sai hàng", "sai hang",
        "gửi thiếu", "gửi sai", "gửi nhầm", "nhắn tin", "nhan tin", "inbox", "chăm sóc", "cham soc",
        "uy tín", "uy tin", "lừa đảo", "lua dao", "phục vụ", "phuc vu", "cskh", "hỗ trợ", "ho tro"
    ],
}

ASPECT_ORDER = list(ASPECT_LEXICON.keys())

def _compile_pat(kws):
    parts = [r"(?<![a-zA-Z0-9à-ỹđ])" + re.escape(k) + r"(?![a-zA-Z0-9à-ỹđ])" for k in sorted(kws, key=len, reverse=True)]
    return re.compile("|".join(parts))

ASPECT_PATTERNS = {a: _compile_pat(kws) for a, kws in ASPECT_LEXICON.items()}

CLAUSE_SPLIT_RE = re.compile(
    r"(?:[.,;!?\n]+|\b(?:nhưng mà|nhưng|tuy nhiên|mỗi tội|chỉ có điều|tuy vậy|nhung ma|nhung|tuy nhien|moi toi)\b)",
    flags=re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Bộ luật xử lý phủ định & từ trung tính tiếng Việt (khắc phục hạn chế Unigram)
# ---------------------------------------------------------------------------
# 1. Phủ định của từ tiêu cực => TÍCH CỰC (vd: "không bị móp", "không kích ứng", "không chê")
NEGATED_NEG_RE = re.compile(
    r"(?<![a-zA-Z0-9à-ỹđ])(?:không|ko|k|kh|chưa|chẳng|chả)\s+(?:có\s+|hề\s+)?(?:bị\s+)?"
    r"(?:móp|méo|vỡ|bể|đổ|chảy|tràn|rách|rò rỉ|lỗi|hỏng|hư|kích ứng|dị ứng|thất vọng|chê|tệ|xấu|đắt|mắc|chậm|lâu|trễ|thiếu|nhầm|sai|rè)"
    r"(?![a-zA-Z0-9à-ỹđ])",
    flags=re.IGNORECASE,
)

# 2. Phủ định của từ tích cực => TIÊU CỰC (vd: "chưa tốt", "không cẩn thận", "chưa hài lòng", "k đẹp")
NEGATED_POS_RE = re.compile(
    r"(?<![a-zA-Z0-9à-ỹđ])(?:chưa|không|ko|k|kh|chẳng|chả|ít|kém|thiếu)\s+"
    r"(?:được\s+|đc\s+|dc\s+|quá\s+|rất\s+|hơi\s+|thật sự\s+|mấy\s+)?"
    r"(?:tốt|tot|ổn|on|đẹp|dep|nhanh|kỹ|kĩ|ky|cẩn thận|can than|chắc chắn|chac chan|hài lòng|hai long|"
    r"ưng|ung|ngon|thơm|thom|mịn|sạch|đáng|đáng tiền|hợp lý|phải chăng|rẻ|nhiệt tình|thân thiện|chu đáo|"
    r"đúng|chính hãng|chất lượng|ok|oke|okay|mượt|bền|rõ|êm|tươi|chỉnh chu|chỉn chu|tử tế|phản hồi|trả lời|rep|hỗ trợ|tặng quà)"
    r"(?![a-zA-Z0-9à-ỹđ])",
    flags=re.IGNORECASE,
)

# 3. Cụm tiêu cực rõ ràng (hay bị OOV hoặc kéo lệch bởi từ tích cực lân cận)
STRONG_NEG_RE = re.compile(
    r"(?<![a-zA-Z0-9à-ỹđ])(?:gói ẩu|đóng ẩu|bọc ẩu|bọc sơ|bọc lỏng|gói sơ|đóng sơ|sơ sài|ẩu tả|"
    r"móp méo|bị móp|bị vỡ|bị bể|bị đổ|bị chảy|rò rỉ|nát bét|vỡ nắp|tuột nắp|"
    r"giao chậm|giao lâu|giao trễ|ship chậm|ship lâu|quá chậm|quá lâu|hơi chậm|hơi lâu|chờ lâu|"
    r"giao thiếu|giao nhầm|giao sai|thiếu hàng|thiếu quà|nhầm hàng|sai hàng|"
    r"hàng giả|hàng nhái|fake|hàng đểu|hàng lỗi|bị lỗi|bị hỏng|hết hạn|kích ứng|dị ứng|"
    r"giá chát|quá chát|hơi chát|giá cao|giá đắt|đắt quá|mắc quá|hơi đắt|quá đắt|hơi mắc|quá mắc|phí tiền|tiếc tiền|"
    r"kém chất lượng|rất tệ|quá tệ|tệ hại|thất vọng|lừa đảo|dở tệ|chán ngắt)"
    r"(?![a-zA-Z0-9à-ỹđ])",
    flags=re.IGNORECASE,
)

# 4. Cụm tích cực rõ ràng (hỗ trợ các câu ngắn OOV như "tuyệt vời", "xuất sắc", "okela", "rất ưng")
STRONG_POS_RE = re.compile(
    r"(?<![a-zA-Z0-9à-ỹđ])(?:tuyệt vời|xuất sắc|quá tuyệt|rất ưng|quá ưng|rất hài lòng|siêu thích|cực thích|"
    r"rất tốt|quá tốt|siêu nhanh|cực nhanh|rất nhanh|rất đẹp|quá đẹp|rất thơm|rất ngon|ổn áp|okela|ưng ý|đáng mua|đáng tiền|"
    r"đóng gói kỹ|đóng gói kĩ|đóng gói cẩn thận|gói cẩn thận|bọc kỹ|bọc kĩ|chỉn chu|chỉnh chu|nhiệt tình|chu đáo|uy tín)"
    r"(?![a-zA-Z0-9à-ỹđ])",
    flags=re.IGNORECASE,
)

# 5. Cụm trung tính / lưng chừng (vd: "tạm ổn", "tạm được", "bình thường", "cũng được")
NEUTRAL_CUE_RE = re.compile(
    r"(?<![a-zA-Z0-9à-ỹđ])(?:tạm ổn|tam on|tạm được|tam duoc|tạm tạm|tàm tạm|bình thường|binh thuong|bth|bt|"
    r"cũng được|cung duoc|cũng ổn|cung on|cx ổn|cx đc|cx dc|tạm chấp nhận|dùng tạm|không quá tốt|không quá tệ)"
    r"(?![a-zA-Z0-9à-ỹđ])",
    flags=re.IGNORECASE,
)


def has_vietnamese_sentiment_cue(text):
    """Kiểm tra câu ngắn ngoài từ điển V có chứa tín hiệu cảm xúc/khía cạnh tiếng Việt hay không."""
    return bool(
        NEGATED_NEG_RE.search(text)
        or NEGATED_POS_RE.search(text)
        or STRONG_NEG_RE.search(text)
        or STRONG_POS_RE.search(text)
        or NEUTRAL_CUE_RE.search(text)
        or detect_aspects(text)
    )


def adjust_clause_sentiment(clause, raw_p_pos):
    """Hiệu chỉnh xác suất mệnh đề theo ngữ cảnh phủ định & trung tính tiếng Việt."""
    p = float(raw_p_pos)
    has_neg_neg = bool(NEGATED_NEG_RE.search(clause))
    # Loại bỏ các cụm phủ định tiêu cực ("không bị móp", "không kích ứng") trước khi dò từ tiêu cực mạnh
    stripped = NEGATED_NEG_RE.sub(" ", clause) if has_neg_neg else clause
    has_neg_pos = bool(NEGATED_POS_RE.search(stripped))
    has_strong_neg = bool(STRONG_NEG_RE.search(stripped))
    has_strong_pos = bool(STRONG_POS_RE.search(clause))
    has_neutral = bool(NEUTRAL_CUE_RE.search(clause))

    if has_neg_pos:
        # Phủ định trực tiếp từ tích cực (vd: "đóng gói chưa tốt", "giao hàng không nhanh")
        p = min(p, 0.14)
    elif has_strong_neg:
        p = min(p, 0.18)
    elif has_neg_neg:
        p = max(p, 0.85)
    elif has_neutral and not has_strong_pos:
        p = 0.50
    elif has_strong_pos:
        p = max(p, 0.85)

    if p <= 0.42:
        lbl = "negative"
    elif p >= 0.58:
        lbl = "positive"
    else:
        lbl = "neutral"
    return lbl, round(p, 4)


def split_clauses(text):
    parts = CLAUSE_SPLIT_RE.split(text)
    clauses = [p.strip() for p in parts if p and p.strip()]
    return clauses if clauses else [text.strip()]


def detect_aspects(text):
    low = text.lower()
    return [a for a in ASPECT_ORDER if ASPECT_PATTERNS[a].search(low)]


def analyze_review_aspects(text, clf):
    """Phân tách mệnh đề và phân loại cảm xúc (Hài lòng / Trung tính / Chưa hài lòng) cho từng khía cạnh."""
    clauses = split_clauses(text)
    aspect_clauses = {a: [] for a in ASPECT_ORDER}
    for cl in clauses:
        for a in detect_aspects(cl):
            aspect_clauses[a].append(cl)
    result = {}
    for a in ASPECT_ORDER:
        cl_list = aspect_clauses[a]
        if not cl_list:
            continue
        combined = ". ".join(cl_list)
        probs = clf.predict_proba_single(combined)
        lbl, p_pos = adjust_clause_sentiment(combined, probs["positive"])
        result[a] = {
            "label": lbl,
            "p_pos": p_pos,
            "clause": combined,
        }
    return result


def classify_overall_sentiment(text, raw_p_pos, aspects):
    """
    Tổng hợp cảm xúc mức toàn bình luận có xét đến:
      - Phủ định tiếng Việt (khi bình luận ngắn/1 mệnh đề như 'đóng gói chưa tốt')
      - Cảm xúc đa khía cạnh trái chiều (vừa có khía cạnh Hài lòng vừa có Chưa hài lòng => 'mixed')
      - Vùng trung tính (từ khóa 'tạm ổn', 'bình thường' hoặc xác suất trong [0.42, 0.58])
    Trả về: (label in {'positive', 'mixed', 'negative'}, p_pos)
    """
    clauses = split_clauses(text)
    if len(clauses) == 1:
        lbl, p_adj = adjust_clause_sentiment(text, raw_p_pos)
        return ("mixed" if lbl == "neutral" else lbl), p_adj

    # Nhiều mệnh đề: kiểm tra trái chiều ở khía cạnh hoặc giữa các mệnh đề
    asp_labels = {info["label"] for info in aspects.values()} if aspects else set()
    if "positive" in asp_labels and "negative" in asp_labels:
        # Tính điểm trung bình có trọng số từ các khía cạnh để phản ánh rõ tính hỗn hợp
        avg_p = sum(info["p_pos"] for info in aspects.values()) / len(aspects)
        return "mixed", round(avg_p, 4)

    # Nếu không có khía cạnh Chưa hài lòng và có ít nhất 1 khía cạnh Hài lòng (Positive hoặc Positive + Neutral)
    # => không để điểm Unigram thô (bị từ 'nhưng'/'sp'/'thì' kéo lệch) lật ngược thành Chưa hài lòng
    if "positive" in asp_labels and "negative" not in asp_labels:
        pos_ps = [info["p_pos"] for info in aspects.values() if info["label"] == "positive"]
        avg_pos = sum(pos_ps) / len(pos_ps)
        return "positive", round(max(raw_p_pos, avg_pos), 4)
    if "negative" in asp_labels and "positive" not in asp_labels:
        neg_ps = [info["p_pos"] for info in aspects.values() if info["label"] == "negative"]
        avg_neg = sum(neg_ps) / len(neg_ps)
        return "negative", round(min(raw_p_pos, avg_neg), 4)
    if asp_labels == {"neutral"}:
        return "mixed", 0.50

    # Nếu không phát hiện khía cạnh, kiểm tra đối lập giữa các mệnh đề
    cl_pos = sum(1 for c in clauses if adjust_clause_sentiment(c, raw_p_pos)[0] == "positive")
    cl_neg = sum(1 for c in clauses if adjust_clause_sentiment(c, raw_p_pos)[0] == "negative")
    if cl_pos > 0 and cl_neg > 0:
        return "mixed", 0.50

    lbl, p_adj = adjust_clause_sentiment(text, raw_p_pos)
    return ("mixed" if lbl == "neutral" else lbl), p_adj
