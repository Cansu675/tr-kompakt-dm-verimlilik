"""SVM referansinin ayni test orneklerindeki tahminini predictions_seed42.csv'e ekler.

scripts/yerel_cikarim_uret.py sadece transformer modellerini (berturk,
distilberturk, mminilm) predictions_seed42.csv'e yaziyordu; SVM bu dosyaya
dahil degildi, bu yuzden McNemar/bootstrap karsilastirmasi SVM'i icermiyordu.
Bu script SVM pipeline'ini (results/svm_baseline/*_svm_pipeline.joblib) ayni
test bolmesi uzerinde calistirip "svm_pred" kolonunu ekler.

Kullanim (proje kok klasorunde, predictions_seed42.csv dosyalari zaten
yerel_cikarim_uret.py ile uretilmis olmali):
    python scripts/svm_tahmin_ekle.py
"""
import json
import re
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

TR_UPPER_MAP = str.maketrans({"İ": "i", "I": "ı", "Ç": "ç", "Ğ": "ğ", "Ö": "ö", "Ş": "ş", "Ü": "ü"})
HTML_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
REPEAT_RE = re.compile(r"(.)\1{2,}")
WS_RE = re.compile(r"\s+")


def clean_text(s: str) -> str:
    """scripts/svm_baseline.py ile ayni temizlik (SVM bununla egitildi)."""
    s = s.translate(TR_UPPER_MAP).lower()
    s = HTML_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = REPEAT_RE.sub(r"\1", s)
    s = WS_RE.sub(" ", s).strip()
    return s


def load_ttc3600_test_raw():
    """scripts/yerel_cikarim_uret.py::load_ttc3600_test ile ayni sira/bolme,
    ama SVM kendi temizligini uygulayacagi icin ham metin donduruyoruz."""
    split = pd.read_csv(ROOT / "results/splits/ttc3600_split_seed42.csv")
    test = split[split.split == "test"]
    data_root = ROOT / "data/TTC-3600_Orj"
    texts, labels = [], []
    for _, row in test.iterrows():
        fp = data_root / row["filepath"]
        try:
            text = fp.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = fp.read_text(encoding="cp1254")
            except UnicodeDecodeError:
                text = fp.read_text(encoding="iso-8859-9")
        texts.append(text)
        labels.append(row["label"])
    return texts, labels


def load_sentiturca_test_raw():
    texts, labels = [], []
    id2label = {0: "olumsuz", 1: "olumlu"}
    with open(ROOT / "data/sentiturca_movies/test.jsonl", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj["text"])
            labels.append(id2label[obj["label"]])
    return texts, labels


def add_svm_column(pred_csv_path, texts, true_labels, pipeline_path, id2label=None):
    df = pd.read_csv(pred_csv_path)
    if len(df) != len(texts) or list(df["true_label"]) != list(true_labels):
        raise ValueError(f"{pred_csv_path}: mevcut tahminlerle bolme/sira eslesmiyor.")

    pipeline = joblib.load(pipeline_path)
    vec, clf = pipeline["vectorizer"], pipeline["classifier"]
    cleaned = [clean_text(t) for t in texts]
    pred = clf.predict(vec.transform(cleaned))
    if id2label is not None:
        pred = [id2label[p] for p in pred]
    df["svm_pred"] = pred
    df.to_csv(pred_csv_path, index=False)
    print(f"  svm_pred eklendi -> {pred_csv_path}")


def main():
    texts, labels = load_ttc3600_test_raw()
    add_svm_column(
        ROOT / "results/ttc3600_asil/predictions_seed42.csv",
        texts, labels,
        ROOT / "results/svm_baseline/ttc3600_svm_pipeline.joblib",
    )

    texts, labels = load_sentiturca_test_raw()
    add_svm_column(
        ROOT / "results/sentiturca_asil/predictions_seed42.csv",
        texts, labels,
        ROOT / "results/svm_baseline/sentiturca_svm_pipeline.joblib",
        id2label={0: "olumsuz", 1: "olumlu"},
    )


if __name__ == "__main__":
    main()
