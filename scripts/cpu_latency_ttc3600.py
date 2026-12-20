"""TTC-3600 ayarlariyla (max_len=256) CPU gecikme olcumu.

CLAUDE.md'deki donanim kuraline gore CPU olculeri yerel bilgisayarda
yapilir (GPU egitimi/olcumleri Colab'da). Gecikme mimariye bagli oldugu
icin, henuz ince ayar yapilmamis taze model agirliklariyla olculebilir;
ince ayar siniflandirma basina ayni boyutta bir baslik ekler, gecikmeyi
degistirmez.

Kullanim (proje kok klasorunde):
    python scripts/cpu_latency_ttc3600.py
"""
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, XLMRobertaTokenizer

MODELS = {
    "berturk": "dbmdz/bert-base-turkish-cased",
    "distilberturk": "dbmdz/distilbert-base-turkish-cased",
    "mminilm": "microsoft/Multilingual-MiniLM-L12-H384",
}
MAX_LEN = 256
NUM_LABELS = 6
N_REPS = 500
N_WARMUP = 50

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "cpu_latency"
OUT.mkdir(parents=True, exist_ok=True)

SAMPLE_TEXT = (
    "Ekonomi bakanligi bugun yaptigi aciklamada enflasyon rakamlarinin "
    "beklentilerin altinda kaldigini ve onumuzdeki donemde yeni tedbirler "
    "alinacagini belirtti. Piyasalar bu aciklamaya olumlu tepki verdi."
)


def get_tokenizer(model_key, hf_name):
    if model_key == "mminilm":
        return XLMRobertaTokenizer.from_pretrained("xlm-roberta-base")
    return AutoTokenizer.from_pretrained(hf_name)


def measure(model, enc, n=N_REPS, warmup=N_WARMUP):
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            model(**enc)
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            model(**enc)
            times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), float(np.percentile(times, 95))


def main():
    cpu_count = torch.get_num_threads()
    print(f"Mevcut CPU iplik sayisi (varsayilan): {cpu_count}")

    rows = []
    for model_key, hf_name in MODELS.items():
        print(f"\n=== {model_key} ({hf_name}) ===")
        tok = get_tokenizer(model_key, hf_name)
        model = AutoModelForSequenceClassification.from_pretrained(hf_name, num_labels=NUM_LABELS)
        enc = tok([SAMPLE_TEXT], truncation=True, max_length=MAX_LEN, padding="max_length", return_tensors="pt")

        torch.set_num_threads(1)
        lat_1_med, lat_1_p95 = measure(model, enc)
        print(f"tek iplik: medyan={lat_1_med:.2f} ms  p95={lat_1_p95:.2f} ms")

        torch.set_num_threads(cpu_count)
        lat_all_med, lat_all_p95 = measure(model, enc)
        print(f"tum cekirdekler ({cpu_count}): medyan={lat_all_med:.2f} ms  p95={lat_all_p95:.2f} ms")

        rows.append({
            "model": model_key,
            "veri": "ttc3600",
            "max_len": MAX_LEN,
            "n_reps": N_REPS,
            "cpu_threads_all": cpu_count,
            "cpu_lat_1thread_med_ms": round(lat_1_med, 3),
            "cpu_lat_1thread_p95_ms": round(lat_1_p95, 3),
            "cpu_lat_allcores_med_ms": round(lat_all_med, 3),
            "cpu_lat_allcores_p95_ms": round(lat_all_p95, 3),
        })

    df = pd.DataFrame(rows)
    out_csv = OUT / "cpu_latency_ttc3600.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nKaydedildi -> {out_csv}")
    print(df)


if __name__ == "__main__":
    main()
