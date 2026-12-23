"""McNemar testi ve bootstrap %95 guven araligi (CLAUDE.md SS6 - Istatistik).

Girdi: results/{ttc3600_asil,sentiturca_asil}/predictions_seed42.csv
       (scripts/yerel_cikarim_uret.py ile uretilir, scripts/svm_tahmin_ekle.py
       ile svm_pred kolonu eklenir; her modelin ayni test ornekleri
       uzerindeki tahminini tutar).

Not: Wilcoxon kullanilmaz (5 tohumla en kucuk p degeri 0.0625, anlamlilik
testi icin yetersiz). Burada McNemar/bootstrap, seed=42'nin (SEED_MAIN)
sabit test tahminleri uzerinde, tek bir kosunun ornek-bazli eslestirilmis
verisiyle hesaplanir.
"""
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
MODEL_KEYS = ["svm", "berturk", "distilberturk", "mminilm"]
N_BOOT = 1000
RNG_SEED = 42


def mcnemar_exact(y_true, pred_a, pred_b):
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    n10 = int((correct_a & ~correct_b).sum())  # a dogru, b yanlis
    n01 = int((~correct_a & correct_b).sum())  # a yanlis, b dogru
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    p = binomtest(min(n10, n01), n, 0.5, alternative="two-sided").pvalue
    return n10, n01, p


def bootstrap_macro_f1_diff(y_true, pred_a, pred_b, n_boot=N_BOOT, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = (f1_score(y_true[idx], pred_a[idx], average="macro")
                     - f1_score(y_true[idx], pred_b[idx], average="macro"))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return diffs.mean(), lo, hi


def analyze(name, csv_path):
    df = pd.read_csv(csv_path)
    y_true = df["true_label"].to_numpy()
    lines = [f"================ {name} (n={len(df)}, tohum=42) ================"]

    lines.append("\n-- Nokta Macro-F1 --")
    f1_point = {}
    for mk in MODEL_KEYS:
        f1_point[mk] = f1_score(y_true, df[f"{mk}_pred"].to_numpy(), average="macro")
        lines.append(f"  {mk}: macro_f1={f1_point[mk]:.4f}")

    lines.append("\n-- McNemar testi (exact, iki yonlu) --")
    for a, b in combinations(MODEL_KEYS, 2):
        pred_a, pred_b = df[f"{a}_pred"].to_numpy(), df[f"{b}_pred"].to_numpy()
        n10, n01, p = mcnemar_exact(y_true, pred_a, pred_b)
        sig = "anlamli (p<0.05)" if p < 0.05 else "anlamli degil"
        lines.append(f"  {a} vs {b}: n10={n10}, n01={n01}, p={p:.4g}  -> {sig}")

    lines.append(f"\n-- Bootstrap %95 GA, Macro-F1 farki ({N_BOOT} tekrar) --")
    for a, b in combinations(MODEL_KEYS, 2):
        pred_a, pred_b = df[f"{a}_pred"].to_numpy(), df[f"{b}_pred"].to_numpy()
        mean_diff, lo, hi = bootstrap_macro_f1_diff(y_true, pred_a, pred_b)
        point_diff = f1_point[a] - f1_point[b]
        verdict = "0'i kapsamiyor -> anlamli" if lo > 0 or hi < 0 else "0'i kapsiyor -> anlamli degil"
        lines.append(f"  {a} - {b}: nokta_fark={point_diff:+.4f}  %95 GA=[{lo:+.4f}, {hi:+.4f}]  ({verdict})")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    for name, csv_rel, out_rel in [
        ("TTC-3600", "results/ttc3600_asil/predictions_seed42.csv", "results/ttc3600_asil/istatistiksel_testler.txt"),
        ("SentiTurca", "results/sentiturca_asil/predictions_seed42.csv", "results/sentiturca_asil/istatistiksel_testler.txt"),
    ]:
        text = analyze(name, ROOT / csv_rel)
        print(text)
        (ROOT / out_rel).write_text(text, encoding="utf-8")
