"""TF-IDF (1-2 gram) + LinearSVC referans modeli.

TTC-3600 (haber kategorisi) ve SentiTurca-movies (duygu analizi) icin
klasik referans modeli egitir ve CLAUDE.md'deki protokole gore
basarim + verimlilik olcumlerini results/svm_baseline/ altina yazar.

Kullanim (proje kok klasorunde):
    python scripts/svm_baseline.py
"""
import json
import re
import time
import statistics
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results" / "svm_baseline"
SPLITS_DIR = ROOT / "results" / "splits"
OUT.mkdir(parents=True, exist_ok=True)
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

# --- Turkce-duyarli kucuk harfe cevirme ---
TR_UPPER_MAP = str.maketrans({"İ": "i", "I": "ı", "Ç": "ç", "Ğ": "ğ", "Ö": "ö", "Ş": "ş", "Ü": "ü"})

HTML_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
REPEAT_RE = re.compile(r"(.)\1{2,}")
WS_RE = re.compile(r"\s+")


def clean_text(s: str) -> str:
    s = s.translate(TR_UPPER_MAP).lower()
    s = HTML_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = REPEAT_RE.sub(r"\1", s)
    s = WS_RE.sub(" ", s).strip()
    return s


def load_ttc3600():
    root = DATA / "TTC-3600_Orj"
    rows = []
    for cat_dir in sorted(root.iterdir()):
        if not cat_dir.is_dir():
            continue
        for fp in sorted(cat_dir.glob("*.txt")):
            text = fp.read_text(encoding="utf-8-sig")
            rows.append({"filepath": f"{cat_dir.name}/{fp.name}", "text": text, "label": cat_dir.name})
    df = pd.DataFrame(rows)

    split_file = SPLITS_DIR / "ttc3600_split_seed42.csv"
    if split_file.exists():
        split_df = pd.read_csv(split_file)
        df = df.merge(split_df[["filepath", "split"]], on="filepath", how="left")
        if df["split"].isna().any():
            raise ValueError("Mevcut split dosyasi guncel veri ile eslesmiyor.")
    else:
        train_df, temp_df = train_test_split(
            df, test_size=0.30, stratify=df["label"], random_state=SEED
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED
        )
        df.loc[train_df.index, "split"] = "train"
        df.loc[val_df.index, "split"] = "val"
        df.loc[test_df.index, "split"] = "test"
        df[["filepath", "label", "split"]].to_csv(split_file, index=False)
        print(f"Yeni TTC-3600 bolme kaydedildi -> {split_file}")

    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    return train["text"].tolist(), train["label"].tolist(), test["text"].tolist(), test["label"].tolist()


def load_sentiturca():
    def _load(name):
        texts, labels = [], []
        with open(DATA / "sentiturca_movies" / f"{name}.jsonl", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                texts.append(d["text"])
                labels.append(d["label"])
        return texts, labels

    train_texts, train_labels = _load("train")
    test_texts, test_labels = _load("test")
    return train_texts, train_labels, test_texts, test_labels


def measure_latency(pipeline_predict, sample_text, n=500, warmup=50):
    """pipeline_predict: tek metni alip tahmin donduren fonksiyon."""
    for _ in range(warmup):
        pipeline_predict([sample_text])
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        pipeline_predict([sample_text])
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), float(np.percentile(times, 95))


def measure_throughput(pipeline_predict, texts, batch=32, n=50):
    batch_texts = (texts * ((batch // max(len(texts), 1)) + 1))[:batch]
    for _ in range(10):
        pipeline_predict(batch_texts)
    t0 = time.perf_counter()
    for _ in range(n):
        pipeline_predict(batch_texts)
    elapsed = time.perf_counter() - t0
    return (batch * n) / elapsed


def run_dataset(veri_adi, train_texts, train_labels, test_texts, test_labels):
    print(f"\n=== {veri_adi} ===")
    train_clean = [clean_text(t) for t in train_texts]
    test_clean = [clean_text(t) for t in test_texts]

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False)
    X_train = vec.fit_transform(train_clean)
    X_test = vec.transform(test_clean)

    clf = LinearSVC(class_weight="balanced", random_state=SEED)
    clf.fit(X_train, train_labels)

    pred = clf.predict(X_test)
    acc = accuracy_score(test_labels, pred)
    macro_f1 = f1_score(test_labels, pred, average="macro")
    weighted_f1 = f1_score(test_labels, pred, average="weighted")
    report = classification_report(test_labels, pred, digits=4)
    cm = confusion_matrix(test_labels, pred)

    print(f"accuracy={acc:.4f}  macro_f1={macro_f1:.4f}  weighted_f1={weighted_f1:.4f}")
    print(report)

    (OUT / f"{veri_adi}_classification_report.txt").write_text(report, encoding="utf-8")
    pd.DataFrame(cm).to_csv(OUT / f"{veri_adi}_confusion_matrix.csv", index=False)

    def pipeline_predict(texts):
        cleaned = [clean_text(t) for t in texts]
        return clf.predict(vec.transform(cleaned))

    lat_med, lat_p95 = measure_latency(pipeline_predict, test_texts[0])
    throughput = measure_throughput(pipeline_predict, test_texts[:32])

    model_path = OUT / f"{veri_adi}_svm_pipeline.joblib"
    joblib.dump({"vectorizer": vec, "classifier": clf}, model_path)
    disk_mb = model_path.stat().st_size / (1024 * 1024)

    proc = psutil.Process()
    mem_before = proc.memory_info().rss / (1024 * 1024)
    for _ in range(20):
        pipeline_predict(test_texts[:32])
    mem_after = proc.memory_info().rss / (1024 * 1024)
    peak_mem_mb = max(mem_before, mem_after)

    return {
        "model": "svm",
        "veri": veri_adi,
        "tohum": SEED,
        "lr": None,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "gpu_lat_med_ms": None,
        "gpu_lat_p95_ms": None,
        "cpu_lat_med_ms": round(lat_med, 3),
        "cpu_lat_p95_ms": round(lat_p95, 3),
        "throughput_ornek_sn": round(throughput, 1),
        "peak_mem_mb": round(peak_mem_mb, 1),
        "disk_mb": round(disk_mb, 2),
        "params_total": None,
        "params_emb": None,
        "vocab_size": len(vec.vocabulary_),
        "not": "",
    }


def main():
    results = []

    ttc_train_t, ttc_train_y, ttc_test_t, ttc_test_y = load_ttc3600()
    results.append(run_dataset("ttc3600", ttc_train_t, ttc_train_y, ttc_test_t, ttc_test_y))

    senti_train_t, senti_train_y, senti_test_t, senti_test_y = load_sentiturca()
    results.append(run_dataset("sentiturca", senti_train_t, senti_train_y, senti_test_t, senti_test_y))

    df = pd.DataFrame(results)
    out_csv = OUT / "svm_baseline_sonuclari.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSonuclar kaydedildi -> {out_csv}")
    print(df[["model", "veri", "accuracy", "macro_f1", "cpu_lat_med_ms", "throughput_ornek_sn", "disk_mb"]])


if __name__ == "__main__":
    main()
