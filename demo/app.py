"""Turkce haber kategorisi / duygu analizi - Gradio demosu.

Iki model ailesi destekler:
  - SVM (TF-IDF + LinearSVC): results/svm_baseline/ altinda, her zaman hazir.
  - Transformer (BERTurk / DistilBERTurk / MiniLM): models/<veri>/<model>/
    altina Colab'dan indirilen agirliklar konulursa kullanilabilir hale gelir
    (bkz. notebooks/02_TTC3600_Deneyler.ipynb ve 03_SentiTurca_Deneyler.ipynb
    son bolum "Model agirliklarini disa aktar"). Klasor yoksa o secenek
    arayuzde gorunmez, demo SVM ile calismaya devam eder.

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
MODELS_DIR = ROOT / "models"

TASKS = {
    "Haber Kategorisi (TTC-3600)": "ttc3600",
    "Duygu Analizi (SentiTurca)": "sentiturca",
}
TRANSFORMER_DISPLAY_NAMES = {
    "berturk": "BERTurk",
    "distilberturk": "DistilBERTurk",
    "mminilm": "MiniLM",
}
SVM_LABEL = "SVM (referans, TF-IDF + LinearSVC)"

TTC3600_LABEL = "Haber Kategorisi (TTC-3600)"
SENTITURCA_LABEL = "Duygu Analizi (SentiTurca)"
EXAMPLES = [
    [TTC3600_LABEL, "Merkez Bankasi, politika faizini degistirmeyerek piyasalarin beklentisini karsiladi; ekonomistler bu kararin enflasyonla mucadelede temkinli bir durus oldugunu belirtti."],
    [TTC3600_LABEL, "Yeni sergide cagdas sanatcilarin tuval calismalari ve heykelleri bir araya geldi; kurator, sergide gelenekselle modern uslubun bulustugunu soyledi."],
    [TTC3600_LABEL, "Uzmanlar, duzenli egzersiz ve dengeli beslenmenin bagisiklik sistemini gucleendirdigini, kronik hastalik riskini de azalttigini vurguladi."],
    [TTC3600_LABEL, "Meclis'te gorusulen yeni yasa tasarisi uzerine muhalefet ve iktidar partileri arasinda sert tartismalar yasandi."],
    [TTC3600_LABEL, "Galatasaray, deplasmanda oynadigi macta son dakika goluyle kazanarak puan farkini uce cikardi."],
    [TTC3600_LABEL, "Sirket, yapay zeka destekli yeni islemcisini tanitti; islemcinin onceki modele gore enerji verimliliginde belirgin bir artis sagladigi aciklandi."],
    [SENTITURCA_LABEL, "Film boyunca hic sikilmadim, senaryo akiciydi ve oyunculuklar gercekten basariliydi."],
    [SENTITURCA_LABEL, "Beklentim yuksekti ama filmi cok sikici buldum, yarisinda salonu terk ettim."],
]

TR_UPPER_MAP = str.maketrans({"İ": "i", "I": "ı", "Ç": "ç", "Ğ": "ğ", "Ö": "ö", "Ş": "ş", "Ü": "ü"})
HTML_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
REPEAT_RE = re.compile(r"(.)\1{2,}")
WS_RE = re.compile(r"\s+")


def clean_text_svm(s: str) -> str:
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


# --- SVM pipeline'lari (her zaman yuklenmeye calisilir) ---

def load_svm_pipeline(veri_adi: str):
    path = SVM_DIR / f"{veri_adi}_svm_pipeline.joblib"
    if not path.exists():
        return None
    bundle = joblib.load(path)
    return bundle["vectorizer"], bundle["classifier"]


SVM_PIPELINES = {veri_adi: load_svm_pipeline(veri_adi) for veri_adi in TASKS.values()}

# --- Transformer modelleri (sadece agirliklar varsa, ilk kullanimda yuklenir) ---
_transformer_cache = {}


def available_transformer_models(veri_adi: str):
    base = MODELS_DIR / veri_adi
    if not base.is_dir():
        return []
    return [m for m in TRANSFORMER_DISPLAY_NAMES if (base / m).is_dir()]


def load_transformer(veri_adi: str, model_key: str):
    cache_key = (veri_adi, model_key)
    if cache_key in _transformer_cache:
        return _transformer_cache[cache_key]

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, XLMRobertaTokenizer

    model_dir = MODELS_DIR / veri_adi / model_key
    if model_key == "mminilm":
        tok = XLMRobertaTokenizer.from_pretrained(model_dir)
    else:
        tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    _transformer_cache[cache_key] = (tok, model, torch)
    return _transformer_cache[cache_key]


def model_choices_for_task(veri_adi: str):
    choices = [SVM_LABEL]
    for model_key in available_transformer_models(veri_adi):
        choices.append(TRANSFORMER_DISPLAY_NAMES[model_key])
    return choices


def predict_svm(veri_adi: str, metin: str):
    bundle = SVM_PIPELINES.get(veri_adi)
    if bundle is None:
        return {}, "SVM modeli bulunamadi: once `python scripts/svm_baseline.py` calistirilmali."

    vec, clf = bundle
    t0 = time.perf_counter()
    x = vec.transform([clean_text_svm(metin)])
    raw = clf.decision_function(x)
    if raw.ndim == 1:  # ikili siniflandirma: tek skor
        s = raw[0]
        scores = np.array([-s, s])
    else:  # coklu sinif: one-vs-rest skorlari
        scores = raw[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    probs = softmax(scores)
    if veri_adi == "sentiturca":
        name_map = {0: "olumsuz", 1: "olumlu"}
        label_probs = {name_map.get(c, str(c)): float(p) for c, p in zip(clf.classes_, probs)}
    else:
        label_probs = {str(c): float(p) for c, p in zip(clf.classes_, probs)}
    info = (
        f"Model: SVM | Cikarim suresi: {elapsed_ms:.2f} ms "
        f"(karar fonksiyonundan softmax ile yaklasik guven skoru, kalibre olasilik degil)"
    )
    return label_probs, info


def predict_transformer(veri_adi: str, model_key: str, metin: str):
    tok, model, torch = load_transformer(veri_adi, model_key)

    t0 = time.perf_counter()
    enc = tok(metin, truncation=True, max_length=256, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**enc).logits[0]
    probs = torch.softmax(logits, dim=-1).numpy()
    elapsed_ms = (time.perf_counter() - t0) * 1000

    id2label = model.config.id2label
    label_probs = {id2label[i]: float(p) for i, p in enumerate(probs)}
    info = (
        f"Model: {TRANSFORMER_DISPLAY_NAMES[model_key]} | Cikarim suresi: {elapsed_ms:.2f} ms "
        f"(softmax olasiligi, CPU)"
    )
    return label_probs, info


def predict(gorev_label: str, model_label: str, metin: str):
    if not metin or not metin.strip():
        return {}, "Lutfen bir metin girin."

    veri_adi = TASKS[gorev_label]
    if model_label == SVM_LABEL:
        return predict_svm(veri_adi, metin)

    model_key = {v: k for k, v in TRANSFORMER_DISPLAY_NAMES.items()}[model_label]
    return predict_transformer(veri_adi, model_key, metin)


def on_gorev_change(gorev_label: str):
    veri_adi = TASKS[gorev_label]
    choices = model_choices_for_task(veri_adi)
    return gr.update(choices=choices, value=choices[0])


def on_example_select(gorev_label: str, _metin: str):
    return on_gorev_change(gorev_label)


with gr.Blocks(title="TR Kompakt Dil Modelleri Demo") as demo:
    gr.Markdown(
        "# Turkce Haber Siniflandirma / Duygu Analizi\n"
        "SVM referans modeli her zaman hazir. BERTurk/DistilBERTurk/MiniLM, "
        "agirliklari `models/<ttc3600|sentiturca>/<model>/` altina konulduysa "
        "secilebilir hale gelir."
    )
    gorev = gr.Radio(list(TASKS.keys()), value=list(TASKS.keys())[0], label="Gorev")
    model_sec = gr.Radio(
        model_choices_for_task(TASKS[list(TASKS.keys())[0]]),
        value=SVM_LABEL,
        label="Model",
    )
    metin = gr.Textbox(lines=4, label="Metin", placeholder="Siniflandirilacak metni buraya yazin...")
    gr.Examples(examples=EXAMPLES, inputs=[gorev, metin], outputs=model_sec, fn=on_example_select, label="Ornek metinler (sunum icin)")
    buton = gr.Button("Tahmin et", variant="primary")
    etiket = gr.Label(label="Tahmin / guven skoru")
    bilgi = gr.Markdown()

    gorev.change(on_gorev_change, inputs=gorev, outputs=model_sec)
    buton.click(predict, inputs=[gorev, model_sec, metin], outputs=[etiket, bilgi])
    metin.submit(predict, inputs=[gorev, model_sec, metin], outputs=[etiket, bilgi])


if __name__ == "__main__":
    demo.launch()
