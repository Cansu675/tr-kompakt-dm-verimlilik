"""Colab'dan inen asil deney sonuclarini yerel CPU gecikme olcumleriyle birlestirir.

CLAUDE.md'deki protokole gore GPU egitimi/olcumleri Colab'da, CPU gecikme
olcumleri yerel i7'de ayri ayri yapiliyor; Colab defterleri cpu_lat_med_ms
sutununu bos birakiyor. Bu script o bosluklari results/cpu_latency/
altindaki CSV'lerden doldurur.

Kullanim (proje kok klasorunde, Colab zip'leri results/ttc3600_asil/ ve
results/sentiturca_asil/ klasorlerine acildiktan sonra):
    python scripts/merge_cpu_results.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CPU_DIR = ROOT / "results" / "cpu_latency"

VERI_SETLERI = {
    "ttc3600": {
        "asil_csv": ROOT / "results" / "ttc3600_asil" / "ttc3600_sonuclari.csv",
        "cpu_csv": CPU_DIR / "cpu_latency_ttc3600.csv",
    },
    "sentiturca": {
        "asil_csv": ROOT / "results" / "sentiturca_asil" / "sentiturca_sonuclari.csv",
        "cpu_csv": CPU_DIR / "cpu_latency_sentiturca.csv",
    },
}


def merge_one(veri_adi: str, asil_csv: Path, cpu_csv: Path) -> Path | None:
    if not asil_csv.exists():
        print(f"[atlandi] {veri_adi}: {asil_csv} henuz yok (Colab zip'ini bu klasore ac).")
        return None
    if not cpu_csv.exists():
        print(f"[atlandi] {veri_adi}: {cpu_csv} bulunamadi.")
        return None

    asil = pd.read_csv(asil_csv)
    cpu = pd.read_csv(cpu_csv)[["model", "cpu_lat_1thread_med_ms", "cpu_lat_allcores_med_ms"]]

    merged = asil.drop(columns=["cpu_lat_med_ms"], errors="ignore").merge(cpu, on="model", how="left")
    # Birincil olcut: tum cekirdekler senaryosu (gercek kullanim durumuna daha yakin).
    merged["cpu_lat_med_ms"] = merged["cpu_lat_allcores_med_ms"]

    missing = merged[merged["cpu_lat_med_ms"].isna()]["model"].unique()
    if len(missing):
        print(f"[uyari] {veri_adi}: su modeller icin CPU gecikmesi eslesmedi: {list(missing)}")

    out_path = asil_csv.with_name(asil_csv.stem + "_ile_cpu.csv")
    merged.to_csv(out_path, index=False)
    print(f"[tamam] {veri_adi}: {out_path}")
    return out_path


def main():
    for veri_adi, paths in VERI_SETLERI.items():
        merge_one(veri_adi, paths["asil_csv"], paths["cpu_csv"])


if __name__ == "__main__":
    main()
