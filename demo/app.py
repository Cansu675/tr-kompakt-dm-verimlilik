"""Turkce haber kategorisi / duygu analizi - Gradio demosu.

Su an icin results/svm_baseline/ altindaki egitilmis TF-IDF + LinearSVC
pipeline'larini kullanir (CLAUDE.md Hedef 5: CPU'da tekil ornek < 100 ms -
SVM bu esigi rahatca gecer). BERTurk/DistilBERTurk/MiniLM ince ayari
bitince, ayni arayuze "model sec" secenegi olarak eklenecek.

Kullanim (proje kok klasorunde):
    pip install -r demo/requirements.txt
    python demo/app.py
"""
import re
import time
from pathlib import Path

import gradio as gr
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SVM_DIR = ROOT / "results" / "svm_baseline"

TR_UPPER_MAP = str.maketrans({"İ": "i", "I": "ı", "Ç": "ç", "Ğ": "ğ", "Ö": "ö", "Ş": "ş", "Ü": "ü"})
HTML_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
REPEAT_RE = re.compile(r"(.)\1{2,}")
WS_RE = re.compile(r"\s+")


def clean_text(s: str) -> str:
    """scripts/svm_baseline.py ile ayni temizlik - egitimle tutarli olmasi icin."""
    s = s.translate(TR_UPPER_MAP).lower()
    s = HTML_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = REPEAT_RE.sub(r"\1", s)
    s = WS_RE.sub(" ", s).strip()
    return s


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def load_pipeline(veri_adi: str):
    path = SVM_DIR / f"{veri_adi}_svm_pipeline.joblib"
    if not path.exists():
        return None
    bundle = joblib.load(path)
    return bundle["vectorizer"], bundle["classifier"]


PIPELINES = {
    "Haber Kategorisi (TTC-3600)": load_pipeline("ttc3600"),
    "Duygu Analizi (SentiTurca)": load_pipeline("sentiturca"),
}


def predict(gorev: str, metin: str):
    if not metin or not metin.strip():
        return {}, "Lutfen bir metin girin."

    bundle = PIPELINES.get(gorev)
    if bundle is None:
        return {}, f"Model bulunamadi: once `python scripts/svm_baseline.py` calistirilmali."

    vec, clf = bundle
    t0 = time.perf_counter()
    x = vec.transform([clean_text(metin)])
    raw = clf.decision_function(x)
    if raw.ndim == 1:  # ikili siniflandirma: tek skor
        s = raw[0]
        scores = np.array([-s, s])
    else:  # coklu sinif: one-vs-rest skorlari
        scores = raw[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    probs = softmax(scores)
    if gorev == "Duygu Analizi (SentiTurca)":
        # SentiTurca-movies veri setinde dogrulanmis haritalama: 0=olumsuz, 1=olumlu.
        name_map = {0: "olumsuz", 1: "olumlu"}
        label_probs = {name_map.get(c, str(c)): float(p) for c, p in zip(clf.classes_, probs)}
    else:
        label_probs = {str(c): float(p) for c, p in zip(clf.classes_, probs)}
    info = (
        f"Cikarim suresi: {elapsed_ms:.2f} ms "
        f"(not: SVM icin karar fonksiyonundan softmax ile elde edilen yaklasik "
        f"guven skoru, kalibre edilmis olasilik degildir)"
    )
    return label_probs, info


with gr.Blocks(title="TR Kompakt Dil Modelleri Demo") as demo:
    gr.Markdown(
        "# Turkce Haber Sinflandirma / Duygu Analizi\n"
        "Su anki surum TF-IDF + LinearSVC referans modelini kullaniyor. "
        "Kompakt transformer modelleri (BERTurk, DistilBERTurk, MiniLM) ince ayar "
        "tamamlanınca eklenecek."
    )
    gorev = gr.Radio(
        list(PIPELINES.keys()),
        value="Haber Kategorisi (TTC-3600)",
        label="Gorev",
    )
    metin = gr.Textbox(lines=4, label="Metin", placeholder="Siniflandirilacak metni buraya yazin...")
    buton = gr.Button("Tahmin et", variant="primary")
    etiket = gr.Label(label="Tahmin / guven skoru")
    bilgi = gr.Markdown()

    buton.click(predict, inputs=[gorev, metin], outputs=[etiket, bilgi])
    metin.submit(predict, inputs=[gorev, metin], outputs=[etiket, bilgi])


if __name__ == "__main__":
    demo.launch()
