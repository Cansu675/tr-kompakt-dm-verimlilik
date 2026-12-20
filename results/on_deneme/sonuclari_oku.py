"""Ön deneme sonuçlarını okuyup özet tablolar yazdırır.

Kullanım (proje klasöründe, terminalde):
    pip install pandas
    python on_deneme/sonuclari_oku.py
"""
from pathlib import Path

import pandas as pd

CSV = Path(__file__).parent / "on_deneme_sonuclari.csv"
df = pd.read_csv(CSV)

ozet_sutunlar = [
    "model", "val_macro_f1", "val_accuracy", "param_toplam_M", "param_govde_bas_M",
    "gpu_b32_ornek_sn", "cpu_b1_medyan_ms", "cikarim_tepe_bellek_MB", "disk_MB",
]

pd.set_option("display.width", 200)
for veri, grup in df.groupby("veri_seti"):
    print(f"\n=== {veri} ===")
    print(grup[ozet_sutunlar].sort_values("val_macro_f1", ascending=False).to_string(index=False))

# Şüpheli ölçümler / notlar
notlar = df[df["not"].notna()][["veri_seti", "model", "not"]]
if not notlar.empty:
    print("\n=== Notlar ===")
    print(notlar.to_string(index=False))
