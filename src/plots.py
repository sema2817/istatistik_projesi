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
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from scipy.stats import norm, t as t_dist

from src.preprocess import detect_iqr_outliers
from src.stats_manual import (
    ALPHA_LEVELS,
    ALT_LABELS_TR,
    _critical_values_and_region,
    prepare_paired_customer_sales,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"] = "DejaVu Sans"


def _save_if_requested(fig: plt.Figure, save_path: Optional[str | Path]) -> None:
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.12, facecolor="white")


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
        figsize=(8.4, 5.7),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 3.4], "hspace": 0.08},
    )

    sns.boxplot(
        x=data,
        ax=ax_box,
        color="#5DADE2",
        flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.45, "markerfacecolor": "#E74C3C"},
        linewidth=1.3,
    )
    ax_box.set(xlabel="")
    fig.suptitle(
        title or f"{xlabel} — Kutu Grafiği (Boxplot) ve Histogram",
        fontsize=12.5,
        fontweight="bold",
        x=0.54,
        y=0.975,
    )

    discrete = col == "Ship Days" and not log_transform
    bins = 35 if not (col == "Ship Days" and not log_transform) else np.arange(-0.5, 8.5, 1.0)
    sns.histplot(
        data,
        bins=bins,
        kde=not discrete,  # kesikli değişkende sürekli yoğunluk eğrisi yanıltıcı olur
        ax=ax_hist,
        color="#2E86C1",
        alpha=0.6,
        edgecolor="white",
    )

    ax_hist.axvline(mean_val, color="#E74C3C", linestyle="--", linewidth=1.8, label=f"Ortalama = {mean_val:.2f}")
    ax_hist.axvline(median_val, color="#27AE60", linestyle="-", linewidth=1.8, label=f"Medyan (Q2) = {median_val:.2f}")
    if out_info["Alt Aykırı Sayısı"] > 0:
        ax_hist.axvline(
            out_info["Alt Sınır"],
            color="#8E44AD",
            linestyle="-.",
            linewidth=1.8,
            label=f"IQR Alt Sınır = {out_info['Alt Sınır']:.2f}",
        )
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
    ax_hist.tick_params(labelsize=10)
    # Lejant eksenin altına, özet bilgi başlıkla kutu grafiği arasına alınır; veriyle çakışmaz
    ax_hist.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3, frameon=True, fontsize=10, handlelength=1.8, columnspacing=1.6
    )

    info_text = (
        f"N = {len(data):,}  |  Q1 = {out_info['Q1']:.2f}  |  Q3 = {out_info['Q3']:.2f}  |  IQR = {out_info['IQR']:.2f}\n"
        f"Çarpıklık = {float(data.skew()):.2f}  |  Aykırı = {out_info['Toplam Aykırı Sayısı']:,} (%{out_info['Aykırı Oranı (%)']:.1f})"
    )
    ax_box.text(
        0.5,
        1.14,
        info_text,
        transform=ax_box.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F8F9F9", "edgecolor": "#BDC3C7"},
    )
    fig.subplots_adjust(top=0.81, bottom=0.18, left=0.11, right=0.97)

    _save_if_requested(fig, save_path)
    return fig


def paired_difference_frame(df: pd.DataFrame) -> pd.DataFrame:
    """T4'ün eşleştirilmiş serilerini ve fark serisini (d = 2018 − 2017) döndürür."""
    paired = prepare_paired_customer_sales(df, year_before=2017, year_after=2018)
    return pd.DataFrame(
        {"2017 harcaması": paired["Y2017"], "2018 harcaması": paired["Y2018"], "Fark (d)": paired["Y2018"] - paired["Y2017"]}
    )


def plot_paired_difference(df: pd.DataFrame, save_path: Optional[str | Path] = None) -> plt.Figure:
    """T4 fark serisinin kutu grafiğini ve histogramını üretir."""
    return plot_hist_boxplot(
        paired_difference_frame(df),
        "Fark (d)",
        title="Müşteri Başına Harcama Farkı (d = 2018 − 2017, $) — Kutu Grafiği ve Histogram",
        save_path=save_path,
    )


def plot_order_time(df: pd.DataFrame, save_path: Optional[str | Path] = None) -> plt.Figure:
    """Order Year ve Order Month için yan yana kutu grafiği ve histogram üretir."""
    fig, axes = plt.subplots(
        2, 2, figsize=(9.6, 4.9), sharex="col", gridspec_kw={"height_ratios": [1.0, 3.2], "hspace": 0.08, "wspace": 0.26}
    )
    for i, (col, title) in enumerate((("Order Year", "Sipariş Yılı (Order Year)"), ("Order Month", "Sipariş Ayı (Order Month)"))):
        data = df[col].astype(float)
        ax_box, ax_hist = axes[0, i], axes[1, i]
        sns.boxplot(x=data, ax=ax_box, color="#5DADE2", linewidth=1.3)
        ax_box.set(xlabel="")
        ax_box.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax_hist.hist(
            data, bins=np.arange(data.min() - 0.5, data.max() + 1.5), color="#2E86C1", alpha=0.6, edgecolor="white"
        )
        ax_hist.axvline(data.mean(), color="#E74C3C", linestyle="--", linewidth=1.8, label=f"Ortalama = {data.mean():.2f}")
        ax_hist.axvline(data.median(), color="#27AE60", linewidth=1.8, label=f"Medyan (Q2) = {data.median():.0f}")
        ax_hist.set_xticks(np.arange(data.min(), data.max() + 1))
        ax_hist.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        ax_hist.tick_params(labelsize=10)
        ax_hist.set_xlabel(col, fontsize=11, fontweight="bold")
        ax_hist.set_ylabel("Satır Sayısı", fontsize=10.5)
        ax_hist.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9.6, frameon=True)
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

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.6))
    total = len(df)

    for ax, (col, title, color) in zip(axes.flat, cols):
        counts = df[col].value_counts()
        names = [str(v).replace(" ", "\n") for v in counts.index]  # uzun adlar eğilmeden iki satıra bölünür
        bars = ax.bar(names, counts.values, color=color, alpha=0.85, edgecolor="white")
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=9)
        ax.set_ylabel("Satır Sayısı", fontsize=10.5)
        ax.tick_params(axis="both", labelsize=10)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, counts.max() * 1.27)

        for bar, val in zip(bars, counts.values):
            pct = val / total * 100.0 if total > 0 else 0.0
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + counts.max() * 0.02,
                f"{val:,}\n(%{pct:.1f})",
                ha="center",
                va="bottom",
                fontsize=9.8,
                fontweight="bold",
            )

    fig.suptitle("Kategorik Değişkenlerin Frekans ve Yüzde Dağılımları", fontsize=13, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.97], h_pad=2.0, w_pad=2.0)
    _save_if_requested(fig, save_path)
    return fig


def _labeled_barh(ax: plt.Axes, values: pd.Series, color: str, label_format: str) -> None:
    """Yatay çubukları çizer; her etiketi kendi çubuğunun ucuna yazar ve eşleşmeyi doğrular."""
    positions = range(len(values))
    bars = ax.barh(positions, values.to_numpy(), color=color, alpha=0.88)
    ax.set_yticks(positions, labels=values.index)
    texts = ax.bar_label(
        bars,
        labels=[label_format.format(v) for v in values],
        padding=4,
        fontsize=9.8,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
    )
    ax.set_xlim(0, float(values.max()) * 1.32)

    for tick, bar, text, (name, value) in zip(ax.get_yticklabels(), bars, texts, values.items(), strict=True):
        center = bar.get_y() + bar.get_height() / 2
        if not (
            tick.get_text() == name
            and abs(tick.get_position()[1] - center) < 1e-9
            and abs(text.xy[1] - center) < 1e-9
            and abs(bar.get_width() - value) < 1e-9
            and text.get_text() == label_format.format(value)
        ):
            raise ValueError(f"Çubuk ve etiket eşleşmiyor: {name}")


def plot_subcategory_sales(
    df: pd.DataFrame,
    top_n: int = 10,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """En yüksek toplam satışa sahip alt kategorilerin toplam ve satır başına ortalama satışını gösterir."""
    grp = (
        df.groupby("Sub-Category")
        .agg(Toplam_Satis=("Sales", "sum"), Ortalama_Satis=("Sales", "mean"))
        .sort_values("Toplam_Satis", ascending=False)
        .head(top_n)
        .iloc[::-1]
    )
    # Çizilecek değerleri ham veriden ayrıca hesaplayıp karşılaştır
    for name, row in grp.iterrows():
        sales = df.loc[df["Sub-Category"] == name, "Sales"]
        if abs(row["Toplam_Satis"] - sales.sum()) > 1e-6 or abs(row["Ortalama_Satis"] - sales.mean()) > 1e-6:
            raise ValueError(f"Alt kategori özeti ham veriyle uyuşmuyor: {name}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 5.2))
    _labeled_barh(ax1, grp["Toplam_Satis"], "#2874A6", "${:,.0f}")
    ax1.set_title("Toplam Satış", fontsize=11, fontweight="bold", pad=9)
    ax1.set_xlabel("Toplam Satış ($)")
    _labeled_barh(ax2, grp["Ortalama_Satis"], "#1ABC9C", "${:,.1f}")
    ax2.set_title("Ortalama Satış (satır başına)", fontsize=11, fontweight="bold", pad=9)
    ax2.set_xlabel("Ortalama Satış ($)")
    for ax in (ax1, ax2):
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.tick_params(labelsize=10)
        ax.grid(axis="y", visible=False)

    fig.suptitle(f"Alt Kategori Bazlı Satış Özeti (toplam satışa göre ilk {top_n})", fontsize=13, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.97], w_pad=2.0)
    _save_if_requested(fig, save_path)
    return fig


# α düzeylerinin rengi, çizgi stili ve etiket yüksekliği (tepe yoğunluğunun oranı)
_ALPHA_STYLES = {
    0.10: {"line": "#9A7D0A", "fill": "#F9E79F", "ls": ":", "lw": 2.2, "height": 0.84},
    0.05: {"line": "#CA6F1E", "fill": "#F0B27A", "ls": "--", "lw": 1.8, "height": 0.66},
    0.01: {"line": "#A93226", "fill": "#D98880", "ls": "-.", "lw": 1.8, "height": 0.48},
}


def plot_hypothesis_distribution(
    result: Dict[str, Any],
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Teorik dağılım (t veya Z) üzerinde α = 0.10, 0.05 ve 0.01 ret bölgelerini, test istatistiğini ve p-değerini çizer."""
    dist_name = result["distribution"]
    df_val = result["df"]
    stat = float(result["statistic"])
    p_value = float(result["p_value"])
    alt = result["alternative"]
    sym = "t" if dist_name == "t" else "z"

    # Büyükten küçüğe α: ret bölgeleri dıştan içe daralır
    alphas = sorted(ALPHA_LEVELS, reverse=True)
    regions = {a: _critical_values_and_region(a, dist_name, alt, df_val) for a in alphas}
    decisions = {
        float(row["Alpha (α)"]): "H₀ Red" if row["p-değeri Kararı"] == "H₀ Red" else "Ret Yok"
        for _, row in result["alpha_table"].iterrows()
    }

    # X ekseni sınırlarını test istatistiğini ve kritik değerleri rahatça gösterecek şekilde ayarla
    max_crit = max(abs(c) for crits, _ in regions.values() for c in crits)
    off_scale = abs(stat) > 8.0
    if off_scale:
        x_lim = max(4.8, max_crit + 1.8)
        stat_x = float(np.sign(stat) * (x_lim - 0.35))
    else:
        x_lim = max(4.5, abs(stat) + 1.15, max_crit + 1.35)
        # Etiket test istatistiğinin dışına alınacaksa sığması için ekseni genişlet
        if 0 < abs(stat) - max_crit < 0.14 + 0.25 * x_lim:
            x_lim = max(x_lim, abs(stat) + 1.8)
        stat_x = stat
    label_span = 0.14 + 0.25 * x_lim  # etiketin x ekseninde kapladığı yaklaşık genişlik

    def pdf(v: Any) -> Any:
        return t_dist.pdf(v, df_val) if dist_name == "t" else norm.pdf(v)

    if dist_name == "t":
        df_txt = f"{df_val:.2f}" if df_val % 1 != 0 else f"{int(df_val)}"
        dist_label = f"Student t-Dağılımı (df = {df_txt})"
    else:
        dist_label = "Standart Normal Dağılım N(0, 1)"

    x = np.linspace(-x_lim, x_lim, 1200)
    y_max = float(pdf(0.0))

    fig, ax = plt.subplots(figsize=(8.6, 5.9))
    ax.plot(x, pdf(x), color="#1B2631", linewidth=2.2, zorder=4)
    ax.axhline(0, color="#7F8C8D", linewidth=0.9)

    def _fill(lo: float, hi: float, **kwargs: Any) -> None:
        seg = np.linspace(lo, hi, 300)
        ax.fill_between(seg, 0, pdf(seg), **kwargs)

    # 1) Ret bölgeleri: her ton yalnızca kendi şeridini boyar, renkler üst üste binmez
    sides = {"two-sided": (-1, 1), "greater": (1,), "less": (-1,)}[alt]
    for side in sides:
        edges = [abs(regions[a][0][-1]) for a in alphas] + [x_lim]
        for i, a in enumerate(alphas):
            style = _ALPHA_STYLES[a]
            crit = side * edges[i]
            _fill(*sorted((crit, side * edges[i + 1])), color=style["fill"], alpha=0.75, linewidth=0, zorder=2)

            # Kritik değer çizgileri basamaklı yükseklikte; etiket çizginin dış yanında durur
            top = y_max * style["height"]
            ax.plot([crit, crit], [0, top], color=style["line"], linestyle=style["ls"], linewidth=style["lw"], zorder=6)
            label_x = crit + side * 0.14
            if 0 < side * (stat_x - crit) < label_span:  # test istatistiği çizgisi etiketi kesecekse onun dışına al
                label_x = stat_x + side * 0.14
                ax.plot([crit, label_x], [top, top], color=style["line"], linewidth=1.0, zorder=5)
            ax.text(
                label_x,
                top,
                f"α = {a:.2f}\n{sym}_kr = {crit:.3f}",
                color=style["line"],
                fontsize=9.2,
                fontweight="bold",
                ha="left" if side > 0 else "right",
                va="center",
                linespacing=1.2,
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
                zorder=7,
            )

    # 2) p-değeri alanı: dolgu yerine mavi tarama, alttaki ret bölgesi tonları görünür kalır
    p_style = {"facecolor": "none", "hatch": "////", "edgecolor": "#2471A3", "linewidth": 0.0, "zorder": 3}
    if not off_scale:
        if alt == "two-sided":
            _fill(-x_lim, -abs(stat), **p_style)
            _fill(abs(stat), x_lim, **p_style)
        elif alt == "greater":
            _fill(stat, x_lim, **p_style)
        else:
            _fill(-x_lim, stat, **p_style)

        # Alan çıplak gözle görülemeyecek kadar küçükse boş köşede yakınlaştırılmış gösterilir
        if alt != "two-sided" and float(pdf(stat)) < 0.01 * y_max:
            inset = ax.inset_axes([0.05 if alt == "greater" else 0.71, 0.40, 0.24, 0.29])
            edge = (stat, x_lim) if alt == "greater" else (-x_lim, stat)
            seg = np.linspace(edge[0] - 0.25, edge[1] + 0.25, 300)
            inset.plot(seg, pdf(seg), color="#1B2631", linewidth=1.6)
            area = np.linspace(*edge, 200)
            inset.fill_between(area, 0, pdf(area), facecolor="#D4E6F1", hatch="////", edgecolor="#2471A3", linewidth=0.0)
            inset.axvline(stat, color="#154360", linewidth=1.8)
            inset.set_xlim(seg[0], seg[-1])
            inset.set_ylim(0, float(pdf(stat)) * 1.6)
            inset.set_yticks([])
            inset.tick_params(labelsize=8)
            inset.grid(False)
            inset.set_title("p-değeri alanı (yakın plan)", fontsize=8.6, pad=4)

    # 3) Test istatistiği çizgisi ve eğri tepesinin üzerinde etiketi
    line_top_y = y_max * 1.02
    ax.plot([stat_x, stat_x], [0, line_top_y], color="#154360", linewidth=2.8, zorder=5.5)
    ax.scatter([stat_x], [float(pdf(stat_x))], color="#154360", s=58, zorder=7)
    ax.annotate(
        f"{sym}_hesap = {stat:.4f}" + (" (eksen dışı)" if off_scale else ""),
        xy=(stat_x, line_top_y),
        xytext=(float(np.clip(stat_x, -x_lim + 1.15, x_lim - 1.15)), y_max * 1.17),
        fontsize=10.5,
        fontweight="bold",
        color="#154360",
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#154360", "lw": 1.4, "shrinkA": 2, "shrinkB": 2},
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#EBF5FB", "edgecolor": "#2980B9", "linewidth": 1.1},
        zorder=9,
    )

    # 4) Özet kutusu eksenin üstünde, lejant altında durur
    decision_txt = "   |   ".join(f"{a:.2f}: {decisions[a]}" for a in sorted(alphas))
    ax.text(
        0.5,
        1.035,
        f"Yön: {ALT_LABELS_TR[alt]}   |   {sym} = {stat:.4f}   |   p = {p_value:.6f}\nα kararları →  {decision_txt}",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color="#1B2631",
        linespacing=1.45,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F4F6F7", "edgecolor": "#5D6D7E", "linewidth": 1.2},
        zorder=10,
    )

    handles: list[Any] = [
        plt.Line2D([0], [0], color="#1B2631", lw=2.2),
        plt.Line2D([0], [0], color="#154360", lw=2.8),
        Patch(facecolor="white", hatch="////", edgecolor="#2471A3", linewidth=0.0),
    ]
    labels = [dist_label, f"Test İstatistiği ({sym} = {stat:.4f})", f"p-Değeri Alanı (p = {p_value:.6f})"]
    for a in alphas:
        style = _ALPHA_STYLES[a]
        handles.append(
            (
                Patch(facecolor=style["fill"], alpha=0.75, linewidth=0),
                plt.Line2D([0], [0], color=style["line"], lw=style["lw"], ls=style["ls"]),
            )
        )
        labels.append(f"α = {a:.2f} ret bölgesi: {regions[a][1]}")
    ax.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        fontsize=9.4,
        columnspacing=1.6,
        handlelength=2.6,
        frameon=True,
        facecolor="white",
        edgecolor="#D5D8DC",
    )

    fig.suptitle(
        f"{result['test_name']} — Teorik Dağılım ve Karar Grafiği (α = 0.01, 0.05, 0.10)",
        fontsize=11.6,
        fontweight="bold",
        x=0.535,
        y=0.98,
    )
    ax.set_xlabel(f"Test İstatistiği ({sym})", fontsize=11, fontweight="bold")
    ax.set_ylabel("Olasılık Yoğunluğu f(x)", fontsize=11)
    ax.set_xlim(-x_lim, x_lim)
    ax.set_ylim(0, y_max * 1.29)

    ax.tick_params(labelsize=10)
    fig.subplots_adjust(top=0.825, bottom=0.235, left=0.10, right=0.97)
    _save_if_requested(fig, save_path)
    return fig


def generate_all_plots(
    df: pd.DataFrame,
    test_results: Dict[str, Dict[str, Any]],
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
    fig = plot_hist_boxplot(df, "Ship Days", title="Kargoya Veriliş Süresi (Ship Days) — Kutu Grafiği ve Histogram", save_path=p3)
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

    p11 = out_dir / "11_order_year_month.png"
    fig = plot_order_time(df, save_path=p11)
    plt.close(fig)
    saved["order_year_month"] = p11

    p12 = out_dir / "12_paired_difference.png"
    fig = plot_paired_difference(df, save_path=p12)
    plt.close(fig)
    saved["paired_difference"] = p12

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
        fig = plot_hypothesis_distribution(res, save_path=pth)
        plt.close(fig)
        saved[key] = pth

    return saved


if __name__ == "__main__":
    from src.preprocess import compute_quantitative_stats, get_full_descriptive_bundle
    from src.stats_manual import build_combined_alpha_summary, build_unit_check, run_all_default_tests
    from src.stats_verify import verify_all_tests

    bundle = get_full_descriptive_bundle()
    df_clean = bundle["df"]
    results = run_all_default_tests(df_clean, alpha=0.05)
    saved_files = generate_all_plots(df_clean, results, output_dir="outputs/plots")

    # Özet CSV raporlarını da outputs/ altına kaydet
    out_root = Path("outputs")
    out_root.mkdir(parents=True, exist_ok=True)
    bundle["quant_stats"].to_csv(out_root / "descriptive_stats.csv", index=False, encoding="utf-8-sig")
    bundle["cov_matrix"].to_csv(out_root / "covariance_matrix.csv", encoding="utf-8-sig")
    alpha_summary = build_combined_alpha_summary(results)
    # Küçük p-değerleri bilimsel gösterime (5.1e-05) dönüşmesin diye 6 basamakla yazılır
    alpha_summary["p-değeri"] = alpha_summary["p-değeri"].map("{:.6f}".format)
    alpha_summary.to_csv(out_root / "alpha_comparison.csv", index=False, encoding="utf-8-sig")
    unit_check = build_unit_check(df_clean, results)
    unit_check["p-değeri"] = unit_check["p-değeri"].map("{:.6f}".format)
    unit_check.to_csv(out_root / "unit_check.csv", index=False, encoding="utf-8-sig")
    paired_frame = paired_difference_frame(df_clean)
    compute_quantitative_stats(paired_frame, list(paired_frame.columns)).to_csv(
        out_root / "paired_descriptive_stats.csv", index=False, encoding="utf-8-sig"
    )
    verify_all_tests(results).to_csv(out_root / "verification_comparison.csv", index=False, encoding="utf-8-sig")

    print(f"Toplam {len(saved_files)} PNG grafik üretildi:")
    for k, v in saved_files.items():
        print(f"  - {k}: {v}")
