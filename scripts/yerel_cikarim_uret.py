"""TTC-3600 ve SentiTurca test kumelerinde, Colab'dan indirilen seed=42
checkpoint'leriyle (models/ttc3600/, models/sentiturca/) ornek-bazli tahmin
uretir. McNemar testi ve bootstrap guven araligi icin gereken y_true/y_pred
ciftlerini saglar (tek basina confusion matrix/classification_report
toplulastirilmis sonuclar bu ciftleri vermez).

Cikti: results/ttc3600_asil/predictions_seed42.csv,
       results/sentiturca_asil/predictions_seed42.csv
"""
import re
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_KEYS = ["berturk", "distilberturk", "mminilm"]


def clean_text_cased(s: str) -> str:
    """notebooks/02_TTC3600_Deneyler.ipynb ile ayni temizlik fonksiyonu."""
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"(.)\1{2,}", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


@torch.inference_mode()
def predict_batch(model, tok, texts, max_len, batch_size=32):
    model.eval()
    preds = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        enc = tok(chunk, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        preds.extend(model(**enc).logits.argmax(-1).tolist())
    return preds


def load_ttc3600_test():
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
        texts.append(clean_text_cased(text))
        labels.append(row["label"])
    return texts, labels


def load_sentiturca_test():
    texts, labels = [], []
    id2label = {0: "olumsuz", 1: "olumlu"}
    with open(ROOT / "data/sentiturca_movies/test.jsonl", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj["text"])
            labels.append(id2label[obj["label"]])
    return texts, labels


def run_dataset(models_dir, texts, true_labels, max_len):
    out = pd.DataFrame({"idx": range(len(texts)), "true_label": true_labels})
    for model_key in MODEL_KEYS:
        tok = AutoTokenizer.from_pretrained(str(models_dir / model_key))
        model = AutoModelForSequenceClassification.from_pretrained(str(models_dir / model_key))
        id2label = model.config.id2label
        pred_ids = predict_batch(model, tok, texts, max_len)
        out[f"{model_key}_pred"] = [id2label[i] for i in pred_ids]
        del model, tok
    return out


def main():
    texts, labels = load_ttc3600_test()
    run_dataset(ROOT / "models/ttc3600", texts, labels, max_len=256).to_csv(
        ROOT / "results/ttc3600_asil/predictions_seed42.csv", index=False)

    texts, labels = load_sentiturca_test()
    run_dataset(ROOT / "models/sentiturca", texts, labels, max_len=128).to_csv(
        ROOT / "results/sentiturca_asil/predictions_seed42.csv", index=False)


if __name__ == "__main__":
    main()
