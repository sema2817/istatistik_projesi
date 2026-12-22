"""Nicel (histogram + boxplot), kategorik ve hipotez testi teorik dağılım grafikleri modülü."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy.stats import norm, t as t_dist

from src.preprocess import detect_iqr_outliers
from src.stats_manual import ALT_LABELS_TR, _critical_values_and_region

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"] = "DejaVu Sans"


def _save_if_requested(fig: plt.Figure, save_path: Optional[str | Path]) -> None:
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")


def plot_hist_boxplot(
    df: pd.DataFrame,
    col: str,
    title: Optional[str] = None,
    save_path: Optional[str | Path] = None,
    log_transform: bool = False,
) -> plt.Figure:
    """Nicel bir değişken için üstte boxplot, altta histogram + KDE + eşik çizgileri üretir."""
    raw = pd.to_numeric(df[col], errors="coerce").dropna()
    data = np.log1p(raw.clip(lower=0)) if log_transform else raw
    xlabel = f"log(1 + {col})" if log_transform else col

    mean_val = float(data.mean())
    median_val = float(data.median())
    out_info = detect_iqr_outliers(data)

    fig, (ax_box, ax_hist) = plt.subplots(
        2,
        1,
        figsize=(10, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.1, 3.2], "hspace": 0.08},
    )

    sns.boxplot(
        x=data,
        ax=ax_box,
        color="#5DADE2",
        flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.45, "markerfacecolor": "#E74C3C"},
        linewidth=1.3,
    )
    ax_box.set(xlabel="")
    ax_box.set_title(
        title or f"{xlabel} — Kutu Grafiği (Boxplot) ve Histogram",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )

    bins = 35 if not (col == "Ship Days" and not log_transform) else np.arange(-0.5, 8.5, 1.0)
    sns.histplot(
        data,
        bins=bins,
        kde=True,
        ax=ax_hist,
        color="#2E86C1",
        alpha=0.6,
        edgecolor="white",
    )

    ax_hist.axvline(mean_val, color="#E74C3C", linestyle="--", linewidth=1.8, label=f"Ortalama = {mean_val:.2f}")
    ax_hist.axvline(median_val, color="#27AE60", linestyle="-", linewidth=1.8, label=f"Medyan (Q2) = {median_val:.2f}")
    if out_info["Toplam Aykırı Sayısı"] > 0 and out_info["Üst Sınır"] < data.max():
        ax_hist.axvline(
            out_info["Üst Sınır"],
            color="#8E44AD",
            linestyle=":",
            linewidth=1.8,
            label=f"IQR Üst Sınır = {out_info['Üst Sınır']:.2f}",
        )

    ax_hist.set_xlabel(xlabel, fontsize=11, fontweight="bold")
    ax_hist.set_ylabel("Frekans", fontsize=11)
    ax_hist.legend(loc="upper right", frameon=True, fontsize=9.5)

    info_text = (
        f"N = {len(data):,}\n"
        f"Q1 = {out_info['Q1']:.2f} | Q3 = {out_info['Q3']:.2f} | IQR = {out_info['IQR']:.2f}\n"
        f"Çarpıklık = {float(data.skew()):.2f} | Aykırı = {out_info['Toplam Aykırı Sayısı']:,} (%{out_info['Aykırı Oranı (%)']:.1f})"
    )
    ax_hist.text(
        0.98,
        0.65,
        info_text,
        transform=ax_hist.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8F9F9", "edgecolor": "#BDC3C7", "alpha": 0.92},
    )

    _save_if_requested(fig, save_path)
    return fig


def plot_categorical_overview(
    df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Category, Segment, Region ve Ship Mode için 2x2 kategorik frekans grafiği üretir."""
    cols = [
        ("Category", "Ürün Kategorisi Dağılımı", "#2E86C1"),
        ("Segment", "Müşteri Segmenti Dağılımı", "#16A085"),
        ("Region", "Bölge (Region) Dağılımı", "#D35400"),
        ("Ship Mode", "Kargo Modu (Ship Mode) Dağılımı", "#7D3C98"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    total = len(df)

    for ax, (col, title, color) in zip(axes.flat, cols):
        counts = df[col].value_counts()
        bars = ax.bar(counts.index.astype(str), counts.values, color=color, alpha=0.85, edgecolor="white")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylabel("Sipariş Sayısı")
        ax.tick_params(axis="x", rotation=12)
        ax.set_ylim(0, counts.max() * 1.18)

        for bar, val in zip(bars, counts.values):
            pct = val / total * 100.0 if total > 0 else 0.0
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + counts.max() * 0.02,
                f"{val:,}\n(%{pct:.1f})",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    fig.suptitle("Kategorik Değişkenlerin Frekans ve Yüzde Dağılımları", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_if_requested(fig, save_path)
    return fig


def plot_subcategory_sales(
    df: pd.DataFrame,
    top_n: int = 10,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """En yüksek toplam satışa sahip alt kategorilerin satış ve sipariş sayısını görselleştirir."""
    grp = (
        df.groupby("Sub-Category")
        .agg(Toplam_Satis=("Sales", "sum"), Ortalama_Satis=("Sales", "mean"), Frekans=("Sales", "count"))
        .sort_values("Toplam_Satis", ascending=False)
        .head(top_n)
        .iloc[::-1]
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    ax1.barh(grp.index, grp["Toplam_Satis"], color="#2874A6", alpha=0.88)
    ax1.set_title(f"En Yüksek Toplam Satış — İlk {top_n} Alt Kategori", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Toplam Satış ($)")
    for i, val in enumerate(grp["Toplam_Satis"]):
        ax1.text(val + grp["Toplam_Satis"].max() * 0.015, i, f"${val:,.0f}", va="center", fontsize=8.5)
    ax1.set_xlim(0, grp["Toplam_Satis"].max() * 1.18)

    ax2.barh(grp.index, grp["Ortalama_Satis"], color="#1ABC9C", alpha=0.88)
    ax2.set_title(f"Ortalama Sipariş Tutarı — İlk {top_n} Alt Kategori", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Ortalama Satış ($)")
    for i, val in enumerate(grp["Ortalama_Satis"]):
        ax2.text(val + grp["Ortalama_Satis"].max() * 0.015, i, f"${val:,.1f}", va="center", fontsize=8.5)
    ax2.set_xlim(0, grp["Ortalama_Satis"].max() * 1.18)

    fig.suptitle("Alt Kategori Bazlı Satış Özeti", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_if_requested(fig, save_path)
    return fig


def plot_hypothesis_distribution(
    result: Dict[str, Any],
    alpha: Optional[float] = None,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Teorik dağılım (t veya Z) üzerinde ret bölgesi, test istatistiği ve p-değeri alanını çizer."""
    dist_name = result["distribution"]
    df_val = result["df"]
    stat = float(result["statistic"])
    p_value = float(result["p_value"])
    alt = result["alternative"]
    alpha_use = float(alpha if alpha is not None else result["alpha"])

    crits, region_str = _critical_values_and_region(alpha_use, dist_name, alt, df_val)
    reject = p_value < alpha_use

    # X ekseni sınırlarını test istatistiğini ve kritik değerleri rahatça gösterecek şekilde ayarla
    max_crit = max(abs(c) for c in crits)
    plot_stat_clamped = stat
    off_scale = False
    if abs(stat) > 8.0:
        x_lim = max(4.8, max_crit + 1.8)
        plot_stat_clamped = float(np.sign(stat) * (x_lim - 0.35))
        off_scale = True
    else:
        x_lim = max(4.5, abs(stat) + 1.15, max_crit + 1.35)

    x = np.linspace(-x_lim, x_lim, 1200)
    if dist_name == "t":
        y = t_dist.pdf(x, df_val)
        y_stat = float(t_dist.pdf(plot_stat_clamped, df_val))
        dist_label = f"Student t-Dağılımı (df = {df_val:.2f})" if df_val % 1 != 0 else f"Student t-Dağılımı (df = {int(df_val)})"
        stat_sym = "t"
    else:
        y = norm.pdf(x)
        y_stat = float(norm.pdf(plot_stat_clamped))
        dist_label = "Standart Normal Dağılım N(0, 1)"
        stat_sym = "z"

    fig, ax = plt.subplots(figsize=(11.0, 6.2))
    ax.plot(x, y, color="#1B2631", linewidth=2.2, label=dist_label, zorder=4)
    ax.axhline(0, color="#7F8C8D", linewidth=0.9)

    y_max = float(np.max(y))

    # 1) Ret bölgesi gölgelendirme (kırmızı) ve kritik değer çizgileri
    def _place_crit_label(c_val: float, is_right: bool, label_txt: str) -> None:
        # Eğrinin üstünde, dış tarafta açık beyaz alana yerleştir; test çizgisiyle çakışmayı önle
        offset = 0.13 if is_right else -0.13
        x_pos = c_val + offset
        if abs(x_pos - plot_stat_clamped) < 0.25:
            x_pos = (max(c_val, plot_stat_clamped) + 0.14) if is_right else (min(c_val, plot_stat_clamped) - 0.14)
        ha = "left" if is_right else "right"
        y_pos = y_max * 0.56
        ax.text(
            x_pos,
            y_pos,
            label_txt,
            color="#922B21",
            fontsize=8.8,
            fontweight="bold",
            ha=ha,
            va="center",
            rotation=90,
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            zorder=7,
        )

    if alt == "two-sided":
        c_left, c_right = crits
        ax.fill_between(x, 0, y, where=(x <= c_left), color="#E74C3C", alpha=0.33, zorder=2)
        ax.fill_between(x, 0, y, where=(x >= c_right), color="#E74C3C", alpha=0.33, zorder=2)
        ax.axvline(c_left, color="#C0392B", linestyle="--", linewidth=1.6, ymax=0.78, zorder=5)
        ax.axvline(c_right, color="#C0392B", linestyle="--", linewidth=1.6, ymax=0.78, zorder=5)
        _place_crit_label(c_left, False, f"{stat_sym}_kr = {c_left:.3f}")
        _place_crit_label(c_right, True, f"{stat_sym}_kr = +{c_right:.3f}")
    elif alt == "greater":
        c_right = crits[0]
        ax.fill_between(x, 0, y, where=(x >= c_right), color="#E74C3C", alpha=0.33, zorder=2)
        ax.axvline(c_right, color="#C0392B", linestyle="--", linewidth=1.6, ymax=0.78, zorder=5)
        _place_crit_label(c_right, True, f"{stat_sym}_kr = {c_right:.3f}")
    else:  # less
        c_left = crits[0]
        ax.fill_between(x, 0, y, where=(x <= c_left), color="#E74C3C", alpha=0.33, zorder=2)
        ax.axvline(c_left, color="#C0392B", linestyle="--", linewidth=1.6, ymax=0.78, zorder=5)
        _place_crit_label(c_left, False, f"{stat_sym}_kr = {c_left:.3f}")

    # 2) p-değeri alanı gölgelendirme (mavi taramalı)
    if not off_scale:
        if alt == "two-sided":
            abs_s = abs(stat)
            ax.fill_between(
                x, 0, y, where=(x <= -abs_s),
                facecolor="#2980B9", alpha=0.28, hatch="///", edgecolor="#1F618D", linewidth=0.5, zorder=3
            )
            ax.fill_between(
                x, 0, y, where=(x >= abs_s),
                facecolor="#2980B9", alpha=0.28, hatch="///", edgecolor="#1F618D", linewidth=0.5, zorder=3
            )
        elif alt == "greater":
            ax.fill_between(
                x, 0, y, where=(x >= stat),
                facecolor="#2980B9", alpha=0.28, hatch="///", edgecolor="#1F618D", linewidth=0.5, zorder=3
            )
        else:
            ax.fill_between(
                x, 0, y, where=(x <= stat),
                facecolor="#2980B9", alpha=0.28, hatch="///", edgecolor="#1F618D", linewidth=0.5, zorder=3
            )

    # 3) Test istatistiği çizgisi ve eğri tepesinin ÜZERİNDE (çakışmasız) anotasyon
    line_top_y = y_max * 0.96
    ax.plot(
        [plot_stat_clamped, plot_stat_clamped],
        [0, line_top_y],
        color="#154360",
        linestyle="-",
        linewidth=2.3,
        zorder=6,
    )
    ax.scatter([plot_stat_clamped], [y_stat], color="#154360", s=58, zorder=7)

    stat_caption = f"{stat_sym}_hesap = {stat:.4f}" + (" (eksen dışı)" if off_scale else "")
    x_text = float(np.clip(plot_stat_clamped, -x_lim + 1.15, x_lim - 1.15))
    ax.annotate(
        stat_caption,
        xy=(plot_stat_clamped, line_top_y),
        xytext=(x_text, y_max * 1.14),
        fontsize=9.5,
        fontweight="bold",
        color="#154360",
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#154360", "lw": 1.4, "shrinkA": 2, "shrinkB": 2},
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#EBF5FB", "edgecolor": "#2980B9", "linewidth": 1.1},
        zorder=9,
    )

    # 4) Özet bilgi şeridi eksenin ÜSTÜNE (dışına), lejant eksenin ALTINA (dışına) yerleştirilir
    crit_str = f"±{crits[1]:.4f}" if len(crits) == 2 else f"{crits[0]:.4f}"
    decision_txt = "KARAR: H₀ REDDEDİLİR" if reject else "KARAR: H₀ REDDEDİLEMEZ"
    box_color = "#FDEDEC" if reject else "#EAFAF1"
    edge_color = "#C0392B" if reject else "#1E8449"
    text_color = "#7B241C" if reject else "#145A32"

    summary_banner = (
        f"Yön: {ALT_LABELS_TR[alt]}   |   Ret Bölgesi: {region_str}\n"
        f"{stat_sym} = {stat:.4f}   |   p = {p_value:.6f}   |   α = {alpha_use:.2f}   |   {decision_txt}"
    )
    ax.text(
        0.5,
        1.03,
        summary_banner,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color=text_color,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": box_color, "edgecolor": edge_color, "linewidth": 1.3},
        zorder=10,
    )

    legend_handles = [
        plt.Line2D([0], [0], color="#1B2631", lw=2.2, label=dist_label),
        Patch(facecolor="#E74C3C", alpha=0.35, edgecolor="#C0392B", label=f"Ret Bölgesi (α = {alpha_use:.2f})"),
        Patch(facecolor="#2980B9", alpha=0.30, hatch="///", edgecolor="#1F618D", label=f"p-Değeri Alanı (p = {p_value:.6f})"),
        plt.Line2D([0], [0], color="#154360", lw=2.3, label=f"Test İstatistiği ({stat_sym} = {stat:.4f})"),
        plt.Line2D([0], [0], color="#C0392B", lw=1.6, ls="--", label=f"Kritik Değer ({crit_str})"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        fontsize=8.8,
        frameon=True,
        facecolor="white",
        edgecolor="#D5D8DC",
    )

    fig.suptitle(
        f"{result['test_name']} — Teorik Dağılım ve Karar Grafiği (α = {alpha_use:.2f})",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    ax.set_xlabel(f"Test İstatistiği ({stat_sym})", fontsize=11, fontweight="bold")
    ax.set_ylabel("Olasılık Yoğunluğu f(x)", fontsize=11)
    ax.set_xlim(-x_lim, x_lim)
    ax.set_ylim(0, y_max * 1.27)

    fig.subplots_adjust(top=0.80, bottom=0.22, left=0.08, right=0.97)
    _save_if_requested(fig, save_path)
    return fig


def generate_all_plots(
    df: pd.DataFrame,
    test_results: Dict[str, Dict[str, Any]],
    alpha: float = 0.05,
    output_dir: str | Path = "outputs/plots",
) -> Dict[str, Path]:
    """Tüm betimsel ve hipotez testi grafiklerini PNG olarak kaydeder."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}

    # 1) Nicel Histogram + Boxplot grafikleri
    p1 = out_dir / "01_sales_hist_boxplot.png"
    fig = plot_hist_boxplot(df, "Sales", title="Sales ($) — Kutu Grafiği ve Histogram", save_path=p1)
    plt.close(fig)
    saved["sales_hist_boxplot"] = p1

    p2 = out_dir / "02_sales_log_hist_boxplot.png"
    fig = plot_hist_boxplot(
        df,
        "Sales",
        title="log(1 + Sales) — Logaritmik Dönüşüm Sonrası Dağılım",
        save_path=p2,
        log_transform=True,
    )
    plt.close(fig)
    saved["sales_log_hist_boxplot"] = p2

    p3 = out_dir / "03_ship_days_hist_boxplot.png"
    fig = plot_hist_boxplot(df, "Ship Days", title="Teslimat Süresi (Ship Days) — Kutu Grafiği ve Histogram", save_path=p3)
    plt.close(fig)
    saved["ship_days_hist_boxplot"] = p3

    # 2) Kategorik grafikler
    p4 = out_dir / "04_categorical_overview.png"
    fig = plot_categorical_overview(df, save_path=p4)
    plt.close(fig)
    saved["categorical_overview"] = p4

    p5 = out_dir / "05_subcategory_sales.png"
    fig = plot_subcategory_sales(df, top_n=10, save_path=p5)
    plt.close(fig)
    saved["subcategory_sales"] = p5

    # 3) 5 Hipotez Testi için teorik dağılım grafikleri
    file_map = {
        "one_sample_t": "06_test1_one_sample_t.png",
        "one_prop_z": "07_test2_one_prop_z.png",
        "two_sample_t": "08_test3_two_sample_t.png",
        "paired_t": "09_test4_paired_t.png",
        "two_prop_z": "10_test5_two_prop_z.png",
    }
    for key, res in test_results.items():
        fname = file_map.get(key, f"test_{key}.png")
        pth = out_dir / fname
        fig = plot_hypothesis_distribution(res, alpha=alpha, save_path=pth)
        plt.close(fig)
        saved[key] = pth

    return saved


if __name__ == "__main__":
    from src.preprocess import get_full_descriptive_bundle
    from src.stats_manual import build_combined_alpha_summary, run_all_default_tests
    from src.stats_verify import verify_all_tests

    bundle = get_full_descriptive_bundle()
    df_clean = bundle["df"]
    results = run_all_default_tests(df_clean, alpha=0.05)
    saved_files = generate_all_plots(df_clean, results, alpha=0.05, output_dir="outputs/plots")

    # Özet CSV raporlarını da outputs/ altına kaydet
    out_root = Path("outputs")
    out_root.mkdir(parents=True, exist_ok=True)
    bundle["quant_stats"].to_csv(out_root / "descriptive_stats.csv", index=False, encoding="utf-8-sig")
    bundle["cov_matrix"].to_csv(out_root / "covariance_matrix.csv", encoding="utf-8-sig")
    build_combined_alpha_summary(results).to_csv(out_root / "alpha_comparison.csv", index=False, encoding="utf-8-sig")
    verify_all_tests(results).to_csv(out_root / "verification_comparison.csv", index=False, encoding="utf-8-sig")

    print(f"Toplam {len(saved_files)} PNG grafik üretildi:")
    for k, v in saved_files.items():
        print(f"  - {k}: {v}")
