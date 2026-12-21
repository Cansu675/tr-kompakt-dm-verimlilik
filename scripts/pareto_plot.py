"""Pareto grafikleri: x = gecikme (ms), y = Macro-F1 (CLAUDE.md SS8 madde 5).

Her veri seti (TTC-3600, SentiTurca) icin iki panelli bir figur uretir:
sol panel GPU gecikmesi (batch=1), sag panel CPU gecikmesi (tum cekirdekler).
SVM referans modeli GPU'da olculmedigi icin yalnizca CPU panelinde gorunur.

Renkler dataviz becerisinin dogrulanmis paletinden (ilk 3 kategorik slot:
mavi/turuncu/camgobegi) + SVM icin notr gri referans noktasi - scatter
formunda all-pairs tavani 3 oldugu icin 4. model (SVM) kategorik degil,
gri bir "referans" noktasi olarak isleniyor.

Kullanim (proje kok klasorunde):
    pip install matplotlib
    python scripts/pareto_plot.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_DIR = RESULTS / "pareto"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Dogrulanmis kategorik slotlar (dataviz skill palette.md): 1=mavi, 2=turuncu, 3=camgobegi
COLORS = {
    "berturk": "#257de0",
    "distilberturk": "#f47230",
    "mminilm": "#00b894",
}
SVM_COLOR = "#666666"  # notr gri - kategorik degil, referans noktasi
TEXT_SECONDARY = "#666666"
TEXT_PRIMARY = "#191919"
GRID_COLOR = "#e7e7e7"
AXIS_COLOR = "#c2c2c2"

DISPLAY_NAMES = {
    "berturk": "BERTurk",
    "distilberturk": "DistilBERTurk",
    "mminilm": "MiniLM",
    "svm": "SVM",
}

VERI_SETLERI = {
    "ttc3600": {
        "asil_csv": RESULTS / "ttc3600_asil" / "ttc3600_sonuclari_ile_cpu.csv",
        "svm_veri_adi": "ttc3600",
        "baslik": "TTC-3600 (haber siniflandirma)",
    },
    "sentiturca": {
        "asil_csv": RESULTS / "sentiturca_asil" / "sentiturca_sonuclari_ile_cpu.csv",
        "svm_veri_adi": "sentiturca",
        "baslik": "SentiTurca-movies (duygu analizi)",
    },
}

SVM_CSV = RESULTS / "svm_baseline" / "svm_baseline_sonuclari.csv"


def load_points(veri_adi, asil_csv, svm_veri_adi):
    """model -> dict(macro_f1_mean, macro_f1_std, gpu_lat_med_ms, cpu_lat_med_ms)"""
    points = {}

    if asil_csv.exists():
        df = pd.read_csv(asil_csv)
        g = df.groupby("model").agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            gpu_lat_med_ms=("gpu_lat_med_ms", "first"),
            cpu_lat_med_ms=("cpu_lat_med_ms", "first"),
        )
        for model, row in g.iterrows():
            points[model] = {
                "macro_f1_mean": row["macro_f1_mean"],
                "macro_f1_std": 0.0 if pd.isna(row["macro_f1_std"]) else row["macro_f1_std"],
                "gpu_lat_med_ms": row["gpu_lat_med_ms"],
                "cpu_lat_med_ms": row["cpu_lat_med_ms"],
            }
    else:
        print(f"[uyari] {asil_csv} bulunamadi, {veri_adi} icin transformer noktalari eksik olacak.")

    if SVM_CSV.exists():
        svm_df = pd.read_csv(SVM_CSV)
        row = svm_df[svm_df["veri"] == svm_veri_adi]
        if not row.empty:
            row = row.iloc[0]
            points["svm"] = {
                "macro_f1_mean": row["macro_f1"],
                "macro_f1_std": 0.0,
                "gpu_lat_med_ms": None,
                "cpu_lat_med_ms": row["cpu_lat_med_ms"],
            }
    else:
        print(f"[uyari] {SVM_CSV} bulunamadi, SVM referans noktasi eksik olacak.")

    return points


def style_axis(ax, xlabel, ylabel, log_x=False):
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=9)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    ax.grid(True, color=GRID_COLOR, linewidth=1, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS_COLOR)
    ax.set_axisbelow(True)


def plot_panel(ax, points, lat_key, model_order, title):
    for model in model_order:
        if model not in points:
            continue
        p = points[model]
        lat = p[lat_key]
        if lat is None or pd.isna(lat):
            continue
        color = COLORS.get(model, SVM_COLOR)
        y = p["macro_f1_mean"]
        yerr = p["macro_f1_std"] if p["macro_f1_std"] > 0 else None
        if yerr:
            ax.errorbar(lat, y, yerr=yerr, fmt="none", ecolor=TEXT_SECONDARY, elinewidth=1, capsize=3, zorder=2)
        ax.scatter(
            [lat], [y], s=140, color=color, edgecolor="white", linewidth=2, zorder=3,
            label=DISPLAY_NAMES.get(model, model),
        )
        ax.annotate(
            DISPLAY_NAMES.get(model, model), (lat, y),
            xytext=(8, 6), textcoords="offset points",
            fontsize=8, color=TEXT_PRIMARY,
        )
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=10, pad=8)


def make_figure(veri_adi, baslik, points):
    model_order = ["berturk", "distilberturk", "mminilm", "svm"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    fig.suptitle(f"Pareto: gecikme vs Macro-F1 - {baslik}", color=TEXT_PRIMARY, fontsize=12, y=1.02)

    plot_panel(axes[0], points, "gpu_lat_med_ms", model_order, "GPU gecikmesi (batch=1)")
    style_axis(axes[0], "Gecikme (ms)", "Macro-F1")

    plot_panel(axes[1], points, "cpu_lat_med_ms", model_order, "CPU gecikmesi (tum cekirdekler)")
    style_axis(axes[1], "Gecikme (ms, log olcek)", "Macro-F1", log_x=True)

    handles, labels = axes[1].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels, loc="lower center", ncol=len(labels),
            frameon=False, labelcolor=TEXT_PRIMARY, fontsize=8,
            bbox_to_anchor=(0.5, -0.05),
        )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    out_path = OUT_DIR / f"pareto_{veri_adi}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[tamam] {out_path}")


def main():
    for veri_adi, cfg in VERI_SETLERI.items():
        points = load_points(veri_adi, cfg["asil_csv"], cfg["svm_veri_adi"])
        if not points:
            print(f"[atlandi] {veri_adi}: hic veri bulunamadi.")
            continue
        make_figure(veri_adi, cfg["baslik"], points)


if __name__ == "__main__":
    main()
