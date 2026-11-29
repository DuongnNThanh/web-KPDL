# -*- coding: utf-8 -*-
"""
Chương 4 - Mục 4.1: Cài đặt thuật toán Multinomial Naive Bayes bằng Python thuần
Đề tài: Xây dựng hệ thống phân tích cảm xúc bình luận tiếng Việt nhằm đánh giá mức độ hài lòng của khách hàng
Nhóm 17 - Trường Đại học Thủy Lợi

- Không dùng thư viện ngoài (scikit-learn, pandas, nltk) và không dùng csv, re, pickle, collections.
- Chỉ dùng dict, list và hàm toán học math.log, math.exp.
- Mô hình chỉ nhận đầu vào là văn bản bình luận review (KHÔNG dùng cột rating).
"""

import math

TRAIN_PATH = "train_text_70.csv"
TEST_PATH = "test_text_30.csv"
MODEL_PATH = "nb_model.txt"

# Bộ ký tự phân cách giống WordTokenizer mặc định của Weka
DELIMITERS = set(" \r\n\t.,;:'\"()?!")


# ---------------------------------------------------------------------------
# Khối 1 - Đọc tệp CSV và tách từ tiếng Việt thuần
# ---------------------------------------------------------------------------
def read_dataset_pure(path):
    """Đọc tệp CSV (review,label) -> list các cặp (review, label)."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().split("\n")
    for line in lines[1:]:                      # bỏ dòng tiêu đề
        line = line.strip()
        if not line:
            continue
        review, label = line.rsplit(",", 1)     # tách tại dấu phẩy cuối cùng
        review = review.strip()
        if len(review) >= 2 and review[0] == '"' and review[-1] == '"':
            review = review[1:-1].replace('""', '"')
        data.append((review, label.strip()))
    return data


def tokenize_pure(text):
    """Chuyển chữ thường và tách từ theo bộ ký tự phân cách của Weka."""
    tokens, current = [], ""
    for ch in text.lower():
        if ch in DELIMITERS:
            if current:
                tokens.append(current)
                current = ""
        else:
            current += ch
    if current:
        tokens.append(current)
    return tokens


# ---------------------------------------------------------------------------
# Khối 2, 3, 4 - Mô hình Multinomial Naive Bayes
# ---------------------------------------------------------------------------
class PureNaiveBayesClassifier:
    def __init__(self, max_features=1000, alpha=1.0):
        self.max_features = max_features
        self.alpha = alpha
        self.classes = ["negative", "positive"]
        self.vocab = {}
        self.class_priors = {}
        self.word_log_probs = {}

    def fit(self, train_data):
        n_samples = len(train_data)
        tokenized = [(tokenize_pure(rev), lbl) for rev, lbl in train_data]

        # Khối 2: xây dựng từ điển V CHỈ từ tập huấn luyện (chống rò rỉ từ điển)
        word_freq = {}
        for tokens, _ in tokenized:
            for t in tokens:                    # tổng số lần xuất hiện của từ t trong tập Train
                word_freq[t] = word_freq.get(t, 0) + 1
        sorted_words = sorted(word_freq.items(), key=lambda x: (-x[1], x[0]))
        if len(sorted_words) > self.max_features:
            cutoff = sorted_words[self.max_features - 1][1]
        else:
            cutoff = 1
        vocab_words = [w for w, freq in sorted_words if freq >= cutoff]
        self.vocab = {w: i for i, w in enumerate(vocab_words)}
        vocab_size = len(self.vocab)

        # Khối 3a: xác suất tiên nghiệm có làm mịn  P(C) = (n_c + 1) / (N + 2)
        class_counts = {c: 0 for c in self.classes}
        for _, lbl in tokenized:
            class_counts[lbl] += 1
        self.class_priors = {
            c: math.log((class_counts[c] + 1.0) / (n_samples + 2.0)) for c in self.classes
        }

        # Khối 3b: đếm số lần xuất hiện của từng từ trong từng lớp
        word_counts_by_class = {c: {w: 0 for w in self.vocab} for c in self.classes}
        total_words_by_class = {c: 0 for c in self.classes}
        for tokens, lbl in tokenized:
            for t in tokens:
                if t in self.vocab:
                    word_counts_by_class[lbl][t] += 1
                    total_words_by_class[lbl] += 1

        # Khối 3c: làm mịn Laplace (công thức 3.4)
        self.word_log_probs = {c: {} for c in self.classes}
        for c in self.classes:
            denom = total_words_by_class[c] + self.alpha * vocab_size
            for w in self.vocab:
                self.word_log_probs[c][w] = math.log((word_counts_by_class[c][w] + self.alpha) / denom)

        self.class_counts = class_counts
        return self

    # Khối 4: dự đoán theo quy tắc MAP + chuẩn hóa Log-Sum-Exp
    def predict_proba_single(self, review):
        tokens = tokenize_pure(review)
        log_scores = {}
        for c in self.classes:
            score = self.class_priors[c]
            for t in tokens:                    # từ lặp lại được cộng nhiều lần (đa thức)
                if t in self.vocab:
                    score += self.word_log_probs[c][t]
            log_scores[c] = score
        max_log = max(log_scores.values())
        exp_scores = {c: math.exp(log_scores[c] - max_log) for c in self.classes}
        total = sum(exp_scores.values())
        return {c: exp_scores[c] / total for c in self.classes}

    def predict_single(self, review):
        probs = self.predict_proba_single(review)
        return "positive" if probs["positive"] >= probs["negative"] else "negative"

    # Lưu / nạp mô hình bằng tệp văn bản thuần (không dùng pickle)
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            for c in self.classes:
                f.write(f"PRIOR\t{c}\t{self.class_priors[c]!r}\n")
            for w in self.vocab:
                f.write(f"WORD\t{w}\t{self.word_log_probs['negative'][w]!r}\t{self.word_log_probs['positive'][w]!r}\n")

    @classmethod
    def load(cls, path):
        model = cls()
        model.word_log_probs = {c: {} for c in model.classes}
        with open(path, "r", encoding="utf-8") as f:
            for line in f.read().split("\n"):
                parts = line.split("\t")
                if parts[0] == "PRIOR":
                    model.class_priors[parts[1]] = float(parts[2])
                elif parts[0] == "WORD":
                    w = parts[1]
                    model.vocab[w] = len(model.vocab)
                    model.word_log_probs["negative"][w] = float(parts[2])
                    model.word_log_probs["positive"][w] = float(parts[3])
        return model


# ---------------------------------------------------------------------------
# Đánh giá: tự đếm 4 ô Ma trận nhầm lẫn
# ---------------------------------------------------------------------------
def evaluate_pure(model, data, title):
    tp_neg = fn_neg = fp_neg = tp_pos = 0
    for review, true_lbl in data:
        pred = model.predict_single(review)
        if true_lbl == "negative" and pred == "negative":
            tp_neg += 1
        elif true_lbl == "negative" and pred == "positive":
            fn_neg += 1
        elif true_lbl == "positive" and pred == "negative":
            fp_neg += 1
        else:
            tp_pos += 1

    total = len(data)
    correct = tp_neg + tp_pos
    acc = correct / total * 100.0
    n_neg, n_pos = tp_neg + fn_neg, fp_neg + tp_pos

    def safe(a, b):
        return a / b if b else 0.0

    prec_neg, rec_neg = safe(tp_neg, tp_neg + fp_neg), safe(tp_neg, n_neg)
    prec_pos, rec_pos = safe(tp_pos, tp_pos + fn_neg), safe(tp_pos, n_pos)
    f1_neg = safe(2 * prec_neg * rec_neg, prec_neg + rec_neg)
    f1_pos = safe(2 * prec_pos * rec_pos, prec_pos + rec_pos)
    w_prec = (prec_neg * n_neg + prec_pos * n_pos) / total
    w_rec = (rec_neg * n_neg + rec_pos * n_pos) / total
    w_f1 = (f1_neg * n_neg + f1_pos * n_pos) / total

    print("=" * 72)
    print(f"KẾT QUẢ ĐÁNH GIÁ MULTINOMIAL NAIVE BAYES (PYTHON THUẦN) - {title}")
    print("=" * 72)
    print(f"Total Number of Instances        : {total}")
    print(f"Correctly Classified Instances   : {correct} ({acc:.4f} %)")
    print(f"Incorrectly Classified Instances : {total - correct} ({100.0 - acc:.4f} %)")
    print("-" * 72)
    print(f"{'Class':<12} {'Precision':>10} {'Recall':>10} {'F-Measure':>10} {'Support':>10}")
    print(f"{'negative':<12} {prec_neg:>10.4f} {rec_neg:>10.4f} {f1_neg:>10.4f} {n_neg:>10}")
    print(f"{'positive':<12} {prec_pos:>10.4f} {rec_pos:>10.4f} {f1_pos:>10.4f} {n_pos:>10}")
    print(f"{'Weighted Avg':<12} {w_prec:>10.4f} {w_rec:>10.4f} {w_f1:>10.4f} {total:>10}")
    print("-" * 72)
    print("=== Confusion Matrix ===")
    print("     a     b   <-- classified as")
    print(f" {tp_neg:>5} {fn_neg:>5} |   a = negative")
    print(f" {fp_neg:>5} {tp_pos:>5} |   b = positive")
    print()


def main():
    train_data = read_dataset_pure(TRAIN_PATH)
    test_data = read_dataset_pure(TEST_PATH)

    model = PureNaiveBayesClassifier(max_features=1000, alpha=1.0)
    model.fit(train_data)

    print(f"Tập huấn luyện : {len(train_data)} mẫu "
          f"({model.class_counts['negative']} negative, {model.class_counts['positive']} positive)")
    print(f"Tập kiểm thử   : {len(test_data)} mẫu")
    print(f"Kích thước từ điển |V| = {len(model.vocab)} từ khóa đặc trưng")
    print(f"log P(negative) = {model.class_priors['negative']:.4f} | "
          f"log P(positive) = {model.class_priors['positive']:.4f}")
    print()

    evaluate_pure(model, train_data, f"USE TRAINING SET ({len(train_data)} mẫu)")
    evaluate_pure(model, test_data, f"SUPPLIED TEST SET ({len(test_data)} mẫu)")

    model.save(MODEL_PATH)
    print(f"[+] Đã lưu mô hình tại: {MODEL_PATH}")


if __name__ == "__main__":
    main()
