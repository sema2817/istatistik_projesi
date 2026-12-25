"""BLM2011 İstatistik ve Olasılık Hesapları — Hipotez Testleri Streamlit Arayüzü."""

from __future__ import annotations

from html import escape
from typing import Any, Dict

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.plots import (
    generate_all_plots,
    paired_difference_frame,
    plot_categorical_overview,
    plot_hist_boxplot,
    plot_hypothesis_distribution,
    plot_order_time,
    plot_paired_difference,
    plot_subcategory_sales,
)
from src.preprocess import VARIABLE_TYPES, compute_quantitative_stats, get_full_descriptive_bundle
from src.stats_manual import (
    ALT_LABELS_TR,
    ERROR_MEANINGS,
    build_combined_alpha_summary,
    build_unit_check,
    format_df,
    one_proportion_z_test,
    one_row_per_order,
    one_sample_t_test,
    paired_coverage,
    paired_t_test,
    prepare_paired_customer_sales,
    run_all_default_tests,
    two_proportion_z_test,
    two_sample_t_test,
)
from src.stats_verify import verify_all_tests, verify_single_test

st.set_page_config(
    page_title="BLM2011 İstatistik & Hipotez Testleri",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .step-card {
        background-color: #1e2430;
        color: #f3f4f6;
        border: 1px solid #334155;
        border-left: 4px solid #3b82f6;
        padding: 0.85rem 1.05rem;
        border-radius: 0.45rem;
        margin-bottom: 0.7rem;
        line-height: 1.55;
    }
    .step-title {
        font-weight: 700;
        font-size: 1.0rem;
        color: #93c5fd;
        margin-bottom: 0.3rem;
    }
    .step-body {
        color: #e5e7eb;
        font-size: 0.94rem;
    }
    .decision-reject {
        background-color: #3b1518;
        border: 1px solid #ef4444;
        color: #fecaca;
        padding: 0.7rem 1.05rem;
        border-radius: 0.45rem;
        font-weight: 700;
        margin-top: 0.5rem;
        margin-bottom: 0.75rem;
    }
    .decision-fail {
        background-color: #112e1d;
        border: 1px solid #22c55e;
        color: #bbf7d0;
        padding: 0.7rem 1.05rem;
        border-radius: 0.45rem;
        font-weight: 700;
        margin-top: 0.5rem;
        margin-bottom: 0.75rem;
    }
    .alpha-strip {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(9.5rem, 1fr));
        gap: 0.25rem 1rem;
        align-items: center;
        background-color: #1e2430;
        color: #e5e7eb;
        border: 1px solid #334155;
        border-left-width: 5px;
        border-radius: 0.45rem;
        padding: 0.55rem 1rem;
        margin-bottom: 0.45rem;
        font-size: 0.94rem;
    }
    .alpha-strip small {
        display: block;
        color: #94a3b8;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.75rem;
        flex-wrap: wrap;
    }
    .stTabs [data-baseweb="tab"] {
        padding-left: 0.85rem;
        padding-right: 1.15rem;
        white-space: nowrap;
        flex-shrink: 0;
        overflow: visible;
    }
    .stTabs [data-baseweb="tab"] p {
        overflow: visible;
        text-overflow: clip;
        padding-right: 0.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _short_decision(val: str) -> str:
    """Tablolarda taşmayı önlemek için kısa ve net karar etiketi döndürür."""
    return "H₀ Red" if val == "H₀ Red" else "Ret Yok"


def _short_direction(alt_label: str) -> str:
    if "Çift" in alt_label:
        return "Çift Yönlü"
    if "Sağ" in alt_label:
        return "Sağ Kuyruk"
    if "Sol" in alt_label:
        return "Sol Kuyruk"
    return alt_label


ALPHA_COLORS = {0.01: "#ec7063", 0.05: "#eb984e", 0.10: "#f4d03f"}
REJECT_COLOR, FAIL_COLOR = "#fca5a5", "#86efac"


def plot_alpha_thresholds(result: Dict[str, Any]) -> plt.Figure:
    """Seçili testin istatistiğini üç α düzeyinin kritik eşikleriyle karşılaştırır.

    İstatistik test yönüne göre yazılır (çift yönlü: |t|, sağ kuyruk: t, sol kuyruk: −t);
    böylece her yönde aynı kural geçerlidir: çizgi çubuğu aşarsa H₀ reddedilir.
    """
    sym, alt, stat = result["distribution"], result["alternative"], float(result["statistic"])
    value, value_label = {
        "two-sided": (abs(stat), f"|{sym}|"),
        "greater": (stat, sym),
        "less": (-stat, f"−{sym}"),
    }[alt]
    rows = [row for _, row in result["alpha_table"].sort_values("Alpha (α)").iterrows()]
    thresholds = [abs(row["critical_values"][-1]) for row in rows]

    # Çok büyük veya ters yönlü istatistikte çubuklar okunur kalsın diye çizgi eksen sınırında durur
    y_top, y_bottom = max(thresholds) * 1.9, -max(thresholds) * 1.5
    line_y = min(max(value, y_bottom * 0.85), y_top * 0.92)
    off_scale = line_y != value

    bg, fg = "#1e2430", "#e5e7eb"
    fig, ax = plt.subplots(figsize=(9.0, 3.5), facecolor=bg)
    ax.set_facecolor(bg)
    ax.bar(
        range(len(rows)),
        thresholds,
        width=0.5,
        color=[ALPHA_COLORS[float(row["Alpha (α)"])] for row in rows],
        alpha=0.85,
        linewidth=0,
        zorder=2,
    )
    ax.axhline(0, color="#64748b", linewidth=1.0, zorder=3)
    # Eşiğin tam yeri ince beyaz çizgiyle işaretlenir; istatistik eşiğe çok yakınken (ör. T4) ikisi ayırt edilir
    ax.hlines(thresholds, [i - 0.25 for i in range(len(rows))], [i + 0.25 for i in range(len(rows))], color="white", linewidth=1.1, zorder=5)
    # Kesikli çizgi, değerin eksen dışında kaldığını ve gerçek konumunda çizilmediğini gösterir
    ax.axhline(line_y, color="#7dd3fc", linewidth=1.5, linestyle="--" if off_scale else "-", zorder=4)
    # Karar, çizgi konumundan değil yazılı farktan da okunabilsin (T4: 1.6201 − 1.6476 = −0.0275)
    for i, threshold in enumerate(thresholds):
        ax.text(
            i,
            max((threshold * 0.25, threshold * 0.65), key=lambda y: abs(y - line_y)),
            f"{value - threshold:+.4f}".replace("-", "−"),
            ha="center",
            va="center",
            color="#111827",
            fontsize=10.5,
            fontweight="bold",
            zorder=6,
        )
    ax.text(
        1.015,
        line_y,
        f"{value_label} = {value:.4f}" + ("\n(eksen dışı)" if off_scale else "") + f"\np = {result['p_value']:.6f}",
        transform=ax.get_yaxis_transform(),
        color="#7dd3fc",
        fontsize=10.5,
        fontweight="bold",
        va="center",
    )

    ax.set_xticks(
        range(len(rows)),
        [f"α = {float(r['Alpha (α)']):.2f}\nKritik: {r['Kritik Değer']}\n{r['p-değeri Kararı']}" for r in rows],
    )
    for tick, row in zip(ax.get_xticklabels(), rows):
        tick.set(color=REJECT_COLOR if row["reject"] else FAIL_COLOR, fontsize=10.5, fontweight="bold")
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylim(min(0.0, line_y * 1.2), max(max(thresholds) * 1.15, line_y * 1.12))
    ax.set_ylabel(f"{value_label} ve kritik eşik", color=fg, fontsize=10.5)
    ax.tick_params(axis="y", colors=fg, labelsize=10)
    ax.grid(axis="y", color="#334155", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.subplots_adjust(left=0.08, right=0.83, top=0.95, bottom=0.25)
    return fig


def render_alpha_comparison(result: Dict[str, Any]) -> None:
    """Seçili test için α eşik grafiğini ve üç satırlık karar şeridini gösterir."""
    st.subheader("Seçili Test İçin α Karşılaştırması")
    fig = plot_alpha_thresholds(result)
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.caption(
        "Çubuklar her α düzeyinin kritik eşiğini, mavi çizgi test istatistiğini gösterir. "
        "Çizgi çubuğun üstüne çıkıyorsa o düzeyde H₀ reddedilir. "
        "Çubuk içindeki sayı istatistik ile eşiğin farkıdır: pozitifse H₀ reddedilir."
        + (" Sol kuyruk testinde istatistik ve eşikler ters işaretle çizilir." if result["alternative"] == "less" else "")
    )
    for _, row in result["alpha_table"].sort_values("Alpha (α)").iterrows():
        alpha_level = float(row["Alpha (α)"])
        color = REJECT_COLOR if row["reject"] else FAIL_COLOR
        st.markdown(
            f'<div class="alpha-strip" style="border-left-color:{ALPHA_COLORS[alpha_level]}">'
            f"<div><b>α = {alpha_level:.2f}</b></div>"
            f'<div><small>Kritik Değer</small>{escape(row["Kritik Değer"])}</div>'
            f'<div><small>Ret Bölgesi</small>{escape(row["Ret Bölgesi"])}</div>'
            f'<div><small>Karar</small><b style="color:{color}">{escape(row["p-değeri Kararı"])}</b></div>'
            "</div>",
            unsafe_allow_html=True,
        )


@st.cache_data(show_spinner="Veri seti yükleniyor ve ön işleniyor...")
def load_bundle(custom_path: str | None = None) -> Dict[str, Any]:
    return get_full_descriptive_bundle(custom_path)


def render_data_and_descriptive_tab(bundle: Dict[str, Any]) -> None:
    df: pd.DataFrame = bundle["df"]
    report: Dict[str, Any] = bundle["report"]
    qdf: pd.DataFrame = bundle["quant_stats"]

    st.header("Veri Seti Tanıtımı, Ön İşleme ve Betimsel İstatistikler")
    st.caption(f"Veri kaynağı: `{report['source_path']}` | Tarih aralığı: {report['date_min']} – {report['date_max']}")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Sipariş Satırı (N)", f"{report['clean_rows']:,}")
    c2.metric("Sütun Sayısı", f"{df.shape[1]}")
    c3.metric("Ortalama Satır Tutarı", f"${df['Sales'].mean():,.2f}")
    c4.metric("Medyan Satır Tutarı (Q2)", f"${df['Sales'].median():,.2f}")
    c5.metric(
        "Sales IQR Aykırı",
        f"{report['sales_outliers']['Toplam Aykırı Sayısı']:,}",
        f"%{report['sales_outliers']['Aykırı Oranı (%)']:.2f}",
    )

    st.caption(
        f"Her satır bir siparişteki tek bir ürün kalemidir: {report['clean_rows']:,} satır, {report['n_orders']:,} sipariş, "
        f"{report['n_customers']:,} müşteri."
    )

    st.subheader("Analizde Kullanılan Değişkenler ve Türleri")
    st.dataframe(
        pd.DataFrame(VARIABLE_TYPES, columns=["Değişken", "Tür", "Açıklama", "Kullanıldığı Yer"]),
        width="stretch",
        hide_index=True,
    )

    with st.expander("Ön İşleme Adımları ve Eksik/Aykırı Değer Kontrolü", expanded=True):
        for idx, step in enumerate(report["steps_summary"], start=1):
            st.markdown(f"**{idx}.** {step}")

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.subheader("Eksik Değer Özeti (Ön İşleme Öncesi)")
            st.dataframe(report["missing_before"], width="stretch", hide_index=True)
        with col_m2:
            st.subheader("IQR Aykırı Değer Özeti (Sales)")
            out_df = pd.DataFrame(
                [
                    {"Metrik": k, "Değer": f"{v:,.4f}" if isinstance(v, float) else f"{v:,}"}
                    for k, v in report["sales_outliers"].items()
                ]
            )
            st.dataframe(out_df, width="stretch", hide_index=True)

    # 18 sütunu yatay taşma olmadan 2 düzenli tam-genişlik tabloya böl
    st.subheader("Nicel Değişkenler — Temel Betimsel İstatistikler")
    basic_cols = [
        "Değişken",
        "N",
        "Ortalama",
        "Medyan (Q2)",
        "Varyans",
        "Std. Sapma",
        "Min",
        "Q1 (%25)",
        "Q3 (%75)",
        "Max",
        "IQR",
    ]
    basic_df = qdf[basic_cols].rename(
        columns={"Medyan (Q2)": "Medyan", "Q1 (%25)": "Q1", "Q3 (%75)": "Q3", "Std. Sapma": "Std"}
    )
    st.dataframe(
        basic_df.style.format(
            {
                "N": "{:,}",
                "Ortalama": "{:,.2f}",
                "Medyan": "{:,.2f}",
                "Varyans": "{:,.2f}",
                "Std": "{:,.2f}",
                "Min": "{:,.3f}",
                "Q1": "{:,.2f}",
                "Q3": "{:,.2f}",
                "Max": "{:,.2f}",
                "IQR": "{:,.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Nicel Değişkenler — Çeyrekler, Çarpıklık ve IQR Aykırı Değer Özeti")
    outlier_cols = [
        "Değişken",
        "Q1 (%25)",
        "Q2 (%50)",
        "Q3 (%75)",
        "IQR",
        "IQR Alt Sınır",
        "IQR Üst Sınır",
        "Aykırı Sayısı",
        "Aykırı Oranı (%)",
        "Çarpıklık (Skew)",
        "Basıklık (Kurt)",
    ]
    outlier_df = qdf[outlier_cols].rename(
        columns={
            "Q1 (%25)": "Q1",
            "Q2 (%50)": "Q2",
            "Q3 (%75)": "Q3",
            "IQR Alt Sınır": "Alt Sınır",
            "IQR Üst Sınır": "Üst Sınır",
            "Aykırı Sayısı": "Aykırı",
            "Aykırı Oranı (%)": "Aykırı (%)",
            "Çarpıklık (Skew)": "Çarpıklık",
            "Basıklık (Kurt)": "Basıklık",
        }
    )
    st.dataframe(
        outlier_df.style.format(
            {
                "Q1": "{:,.2f}",
                "Q2": "{:,.2f}",
                "Q3": "{:,.2f}",
                "IQR": "{:,.2f}",
                "Alt Sınır": "{:,.2f}",
                "Üst Sınır": "{:,.2f}",
                "Aykırı": "{:,}",
                "Aykırı (%)": "{:.2f}%",
                "Çarpıklık": "{:.3f}",
                "Basıklık": "{:.3f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.subheader("T4 Eşleştirilmiş Serileri — Betimsel İstatistikler")
    paired_frame = paired_difference_frame(df)
    paired_stats = compute_quantitative_stats(paired_frame, list(paired_frame.columns)).drop(columns=["Q2 (%50)"])
    st.dataframe(
        paired_stats.style.format(precision=2, thousands=","),
        width="stretch",
        hide_index=True,
    )
    cov = paired_coverage(df)
    st.caption(
        f"2017'de {cov['before']}, 2018'de {cov['after']} müşteri alışveriş yapmıştır. İki yılda da görülen {cov['both']} müşteri "
        f"eşleştirilmiş, yalnızca bir yılda görülen {cov['excluded']} müşteri T4 dışında kalmıştır."
    )

    col_cov, col_corr = st.columns(2)
    with col_cov:
        st.subheader("Değişkenler Arası Kovaryans Matrisi")
        st.dataframe(bundle["cov_matrix"].style.format("{:,.4f}"), width="stretch")
    with col_corr:
        st.subheader("Pearson Korelasyon Matrisi (Ek Bilgi)")
        st.dataframe(bundle["corr_matrix"].style.format("{:.4f}"), width="stretch")

    st.subheader("Kategorik Değişken Özetleri")
    selected_cat = st.selectbox(
        "İncelenecek kategorik değişkeni seçin:",
        options=list(bundle["cat_summaries"].keys()),
        index=0,
    )
    st.dataframe(
        bundle["cat_summaries"][selected_cat].style.format(
            {
                "Frekans": "{:,}",
                "Oran (%)": "{:.2f}%",
                "Toplam Satış ($)": "${:,.2f}",
                "Ortalama Satış ($)": "${:,.2f}",
                "Medyan Satış ($)": "${:,.2f}",
                "Std. Sapma ($)": "${:,.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    with st.expander("Veri Seti Önizlemesi (İlk 50 Satır)"):
        st.dataframe(df.head(50), width="stretch", hide_index=True)


def render_test_selection_tab(df: pd.DataFrame, default_results: Dict[str, Dict[str, Any]], alpha: float) -> None:
    st.header("Hipotez Testi Seçimi, 11 Adımlık Analiz ve Doğrulama")

    test_options = {
        "one_sample_t": "1. Tek Örneklem Ortalama t-Testi (One-Sample T-Test)",
        "one_prop_z": "2. Tek Örneklem Oran z-Testi (One-Proportion Z-Test)",
        "two_sample_t": "3. Bağımsız İki Örneklem Ortalama t-Testi (Independent Two-Sample T-Test)",
        "paired_t": "4. Bağımlı İki Örneklem Ortalama t-Testi (Paired-Sample T-Test)",
        "two_prop_z": "5. İki Örneklem Oran z-Testi (Two-Proportion Z-Test)",
    }

    col_sel, col_mode = st.columns([2.2, 1.0])
    with col_sel:
        selected_key = st.selectbox(
            "Uygulanacak hipotez testini seçin:",
            options=list(test_options.keys()),
            format_func=lambda k: test_options[k],
        )
    with col_mode:
        custom_mode = st.toggle("Özel Parametrelerle Test Et", value=False)

    if not custom_mode:
        result = default_results[selected_key]
    else:
        st.info("Aşağıdaki parametreleri değiştirerek manuel hesap ve scipy/statsmodels doğrulamasını canlı test edebilirsiniz.")
        alt_choices = ["two-sided", "greater", "less"]

        if selected_key == "one_sample_t":
            c1, c2, c3 = st.columns(3)
            var_col = c1.selectbox("Nicel Değişken", ["Sales", "Ship Days"])
            default_mu = 220.0 if var_col == "Sales" else 4.0
            mu0 = c2.number_input("Hipotez Edilen Ortalama (μ₀)", value=default_mu, step=1.0)
            alt = c3.selectbox("Test Yönü", alt_choices, format_func=lambda a: ALT_LABELS_TR[a])
            data = one_row_per_order(df) if var_col == "Ship Days" else df  # Ship Days sipariş düzeyindedir
            result = one_sample_t_test(data[var_col], mu0=mu0, alternative=alt, alpha=alpha, variable_name=var_col)

        elif selected_key == "one_prop_z":
            c1, c2, c3 = st.columns(3)
            event_choice = c1.selectbox(
                "İkili Olay (Başarı Tanımı)",
                [
                    "Yüksek Tutarlı Satır (Sales ≥ 200$)",
                    "Standard Class Kargo",
                    "Consumer Segmenti",
                    "Hızlı Kargolama (Ship Days ≤ 2 gün)",
                ],
            )
            mask_map = {
                "Yüksek Tutarlı Satır (Sales ≥ 200$)": (df["Sales"] >= 200.0, 0.25),
                "Standard Class Kargo": (df["Ship Mode"] == "Standard Class", 0.60),
                "Consumer Segmenti": (df["Segment"] == "Consumer", 0.50),
                "Hızlı Kargolama (Ship Days ≤ 2 gün)": (df["Ship Days"] <= 2, 0.22),
            }
            mask, def_p0 = mask_map[event_choice]
            if "Sales" not in event_choice:  # diğer olaylar sipariş düzeyindedir: her sipariş bir kez sayılır
                mask = mask[one_row_per_order(df).index]
            p0 = c2.slider("Hipotez Edilen Oran (p₀)", min_value=0.05, max_value=0.95, value=def_p0, step=0.01)
            alt = c3.selectbox("Test Yönü", alt_choices, format_func=lambda a: ALT_LABELS_TR[a])
            result = one_proportion_z_test(
                successes=int(mask.sum()),
                n=len(mask),
                p0=p0,
                alternative=alt,
                alpha=alpha,
                event_label=event_choice,
            )

        elif selected_key == "two_sample_t":
            c1, c2, c3, c4 = st.columns(4)
            grp_col = c1.selectbox("Gruplama Sütunu", ["Category", "Segment", "Region"])
            vals = sorted(df[grp_col].dropna().unique().tolist())
            g1 = c2.selectbox("Grup 1", vals, index=0)
            g2 = c3.selectbox("Grup 2", vals, index=min(1, len(vals) - 1))
            alt = c4.selectbox("Test Yönü", alt_choices, index=1, format_func=lambda a: ALT_LABELS_TR[a])
            if g1 == g2:
                st.warning("Lütfen birbirinden farklı iki grup seçin.")
                return
            result = two_sample_t_test(
                df.loc[df[grp_col] == g1, "Sales"],
                df.loc[df[grp_col] == g2, "Sales"],
                group1_name=str(g1),
                group2_name=str(g2),
                alternative=alt,
                alpha=alpha,
                variable_name="Sales ($)",
            )

        elif selected_key == "paired_t":
            c1, c2, c3, c4 = st.columns(4)
            years = sorted(df["Order Year"].unique().tolist())
            y_before = c1.selectbox("Önceki Yıl", years, index=max(0, len(years) - 2))
            y_after = c2.selectbox("Sonraki Yıl", years, index=len(years) - 1)
            agg_mode = c3.selectbox(
                "Müşteri Özeti",
                ["sum", "mean"],
                format_func=lambda x: "Toplam Satış" if x == "sum" else "Ortalama Satış",
            )
            alt = c4.selectbox("Test Yönü", alt_choices, index=1, format_func=lambda a: ALT_LABELS_TR[a])
            if y_before == y_after:
                st.warning("Lütfen farklı iki yıl seçin.")
                return
            paired_df = prepare_paired_customer_sales(df, year_before=y_before, year_after=y_after, agg=agg_mode)
            result = paired_t_test(
                paired_df[f"Y{y_after}"],
                paired_df[f"Y{y_before}"],
                after_label=f"{y_after} Müşteri Harcaması ({agg_mode})",
                before_label=f"{y_before} Müşteri Harcaması ({agg_mode})",
                alternative=alt,
                alpha=alpha,
            )

        else:  # two_prop_z
            c1, c2, c3, c4 = st.columns(4)
            grp_col = c1.selectbox("Gruplama Sütunu", ["Segment", "Category", "Region"])
            vals = sorted(df[grp_col].dropna().unique().tolist())
            g1 = c2.selectbox("Grup 1", vals, index=0)
            g2 = c3.selectbox("Grup 2", vals, index=min(1, len(vals) - 1))
            event_type = c4.selectbox("Başarı Olayı", ["Hızlı Kargolama (≤ 2 gün)", "Yüksek Satış (≥ 200$)"])
            order_level = "Hızlı" in event_type and grp_col != "Category"
            unit = st.selectbox(
                "Gözlem Birimi",
                ["Sipariş", "Sipariş satırı"] if order_level else ["Sipariş satırı"],
                help="Kargoya veriliş süresi aynı siparişin bütün satırlarında aynıdır; bu yüzden her sipariş bir kez sayılır.",
            )
            data = one_row_per_order(df) if unit == "Sipariş" else df
            alt = st.selectbox("Test Yönü", alt_choices, index=2, format_func=lambda a: ALT_LABELS_TR[a])
            if g1 == g2:
                st.warning("Lütfen birbirinden farklı iki grup seçin.")
                return
            d1 = data[data[grp_col] == g1]
            d2 = data[data[grp_col] == g2]
            cond = (lambda d: d["Ship Days"] <= 2) if "Hızlı" in event_type else (lambda d: d["Sales"] >= 200.0)
            result = two_proportion_z_test(
                x1=int(cond(d1).sum()),
                n1=len(d1),
                x2=int(cond(d2).sum()),
                n2=len(d2),
                group1_name=str(g1),
                group2_name=str(g2),
                event_label=event_type,
                alternative=alt,
                alpha=alpha,
            )

    # Üst özet metrikler
    verify_row = verify_single_test(result)
    reject_now = result["p_value"] < alpha
    stat_symbol = result["distribution"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Test İstatistiği ({stat_symbol})", f"{result['statistic']:.6f}")
    m2.metric("Serbestlik Derecesi (df)", "— (z-testi)" if result["df"] is None else format_df(result["df"]))
    m3.metric("p-Değeri", f"{result['p_value']:.6f}")
    m4.metric(f"Karar (α = {alpha:.2f})", "H₀ Red" if reject_now else "Ret Yok")

    banner_cls = "decision-reject" if reject_now else "decision-fail"
    banner_txt = (
        f"α = {alpha:.2f} düzeyinde p = {result['p_value']:.6f} < {alpha:.2f} → H₀ REDDEDİLİR."
        if reject_now
        else f"α = {alpha:.2f} düzeyinde p = {result['p_value']:.6f} ≥ {alpha:.2f} → H₀ REDDEDİLEMEZ (Ret Yok)."
    )
    st.markdown(f'<div class="{banner_cls}">{banner_txt}</div>', unsafe_allow_html=True)

    st.subheader("Kullanılan Formül")
    st.latex(result["formula_latex"])

    # Teorik dağılım grafiği tam genişlikte
    st.subheader("Teorik Dağılım Grafiği (α = 0.01, 0.05, 0.10)")
    fig = plot_hypothesis_distribution(result)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    render_alpha_comparison(result)

    # α Karar Tablosu — tam genişlikte, kesilme olmadan
    st.subheader("α ∈ {0.01, 0.05, 0.10} Karar Tablosu")
    alpha_disp = result["alpha_table"].drop(columns=["reject", "critical_values"]).copy()
    alpha_disp["Kritik Değer Kararı"] = alpha_disp["Kritik Değer Kararı"].map(_short_decision)
    alpha_disp["p-değeri Kararı"] = alpha_disp["p-değeri Kararı"].map(_short_decision)
    alpha_disp = alpha_disp.rename(
        columns={
            "Alpha (α)": "α",
            "Test İstatistiği": "İstatistik",
            "p-değeri": "p-Değeri",
            "Kritik Değer Kararı": "Kritik Karar",
            "p-değeri Kararı": "p Kararı",
            "Yöntemler Uyumlu": "Uyum",
        }
    )
    st.dataframe(
        alpha_disp,
        width="stretch",
        hide_index=True,
        column_config={
            "α": st.column_config.NumberColumn("α", format="%.2f", help="Anlamlılık düzeyi"),
            "Kritik Değer": st.column_config.TextColumn("Kritik Değer"),
            "Ret Bölgesi": st.column_config.TextColumn("Ret Bölgesi"),
            "İstatistik": st.column_config.NumberColumn("İstatistik", format="%.4f"),
            "p-Değeri": st.column_config.NumberColumn("p-Değeri", format="%.6f"),
            "Kritik Karar": st.column_config.TextColumn(
                "Kritik Karar", help="H₀ Red: Sıfır hipotezi reddedilir | Ret Yok: H₀ reddedilemez"
            ),
            "p Kararı": st.column_config.TextColumn(
                "p Kararı", help="H₀ Red: p < α | Ret Yok: p ≥ α (H₀ reddedilemez)"
            ),
            "Uyum": st.column_config.TextColumn("Uyum"),
        },
    )
    st.caption("Not: **H₀ Red** = Sıfır hipotezi reddedilir; **Ret Yok** = Sıfır hipotezi reddedilemez (p ≥ α).")

    # Scipy / Statsmodels doğrulaması — tam genişlikte
    st.subheader("Scipy / Statsmodels Doğrulaması")
    ver_display = pd.DataFrame(
        [
            {
                "Ölçüm": "Test İstatistiği",
                "Manuel (Formül)": f"{verify_row['Manuel İstatistik']:.10f}",
                "Kütüphane": f"{verify_row['Kütüphane İstatistik']:.10f}",
                "Fark |Δ|": f"{verify_row['İstatistik Farkı |Δ|']:.2e}",
                "Durum": verify_row["Doğrulama"],
            },
            {
                "Ölçüm": "p-Değeri",
                "Manuel (Formül)": f"{verify_row['Manuel p-değeri']:.10f}",
                "Kütüphane": f"{verify_row['Kütüphane p-değeri']:.10f}",
                "Fark |Δ|": f"{verify_row['p-değeri Farkı |Δ|']:.2e}",
                "Durum": verify_row["Doğrulama"],
            },
        ]
    )
    st.dataframe(ver_display, width="stretch", hide_index=True)
    st.caption(f"Doğrulama Fonksiyonu: `{verify_row['Kütüphane Fonksiyonu']}` — Durum: **{verify_row['Doğrulama']}**")

    # 11 Adımlık Hipotez Testi Raporu — yüksek kontrastlı koyu kartlar
    st.subheader("11 Adımlık Hipotez Testi Raporu")
    for step in result["steps"]:
        content_html = step["content"].replace("\n", "<br>")
        st.markdown(
            f'<div class="step-card">'
            f'<div class="step-title">Adım {step["step_no"]}: {step["title"]}</div>'
            f'<div class="step-body">{content_html}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )


def alpha_commentary(results: Dict[str, Dict[str, Any]]) -> str:
    """α yorumunu ekrandaki sonuçlardan üretir; veri değişince metin de değişir."""
    changing, fixed = [], []
    for res in results.values():
        table = res["alpha_table"].sort_values("Alpha (α)")
        rejected = [f"{a:.2f}" for a, r in zip(table["Alpha (α)"], table["reject"]) if r]
        kept = [f"{a:.2f}" for a, r in zip(table["Alpha (α)"], table["reject"]) if not r]
        head = f"**{res['test_name']}** (p = {res['p_value']:.6f}): "
        if rejected and kept:
            changing.append(head + f"H₀, α = {' ve '.join(kept)} için reddedilemez; α = {' ve '.join(rejected)} için reddedilir.")
        else:
            fixed.append(head + ("H₀ üç düzeyde de reddedilir." if rejected else "H₀ hiçbir düzeyde reddedilemez."))
    lines = [
        "- **Anlamlılık düzeyi (α)**, doğru olan bir sıfır hipotezini yanlışlıkla reddetme olasılığıdır (**I. Tip Hata**).",
        "- α küçüldükçe (0.10 → 0.05 → 0.01) ret bölgesi daralır; I. Tip Hata olasılığı azalır, II. Tip Hata (β) riski artar.",
        "- **Kararı α'ya göre değişen testler:**" + ("" if changing else " yok"),
        *(f"  - {t}" for t in changing),
        "- **Kararı sabit kalan testler:**" + ("" if fixed else " yok"),
        *(f"  - {t}" for t in fixed),
    ]
    return "\n".join(lines)


def error_table(results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Her test için hata türlerinin anlamını ve seçili α'daki olası hatayı listeler."""
    return pd.DataFrame(
        [
            {
                "Test": res["test_name"],
                "I. Tip Hata": ERROR_MEANINGS[key][0],
                "II. Tip Hata": ERROR_MEANINGS[key][1],
                f"Olası hata (α = {res['alpha']:.2f})": "I. Tip" if res["p_value"] < res["alpha"] else "II. Tip",
            }
            for key, res in results.items()
        ]
    )


def render_alpha_comparison_tab(df: pd.DataFrame, default_results: Dict[str, Dict[str, Any]]) -> None:
    st.header("Anlamlılık Düzeyi (α ∈ {0.01, 0.05, 0.10}) Karşılaştırması ve Kütüphane Doğrulaması")

    summary_df = build_combined_alpha_summary(default_results).copy()
    summary_df["Yön"] = summary_df["Yön"].map(_short_direction)
    summary_df["df"] = summary_df["df"].replace("-", "— (z-testi)")
    for col in ("α = 0.01", "α = 0.05", "α = 0.10"):
        summary_df[col] = summary_df[col].map(_short_decision)
    summary_df = summary_df.rename(
        columns={
            "Test İstatistiği": "İstatistik",
            "p-değeri": "p-Değeri",
            "α Duyarlılığı": "α Etkisi",
        }
    )

    st.subheader("5 Zorunlu Test İçin α Karşılaştırma Matrisi")
    st.dataframe(
        summary_df,
        width="stretch",
        hide_index=True,
        column_config={
            "İstatistik": st.column_config.NumberColumn("İstatistik", format="%.4f"),
            "p-Değeri": st.column_config.NumberColumn("p-Değeri", format="%.6f"),
            "α = 0.01": st.column_config.TextColumn("α = 0.01", help="H₀ Red veya Ret Yok (H₀ Reddedilemez)"),
            "α = 0.05": st.column_config.TextColumn("α = 0.05", help="H₀ Red veya Ret Yok (H₀ Reddedilemez)"),
            "α = 0.10": st.column_config.TextColumn("α = 0.10", help="H₀ Red veya Ret Yok (H₀ Reddedilemez)"),
        },
    )
    st.caption("Kısaltma: **H₀ Red** = Sıfır hipotezi reddedilir; **Ret Yok** = Sıfır hipotezi reddedilemez.")

    st.subheader("Anlamlılık Düzeyi Değişiminin Sonuçlara Etkisi")
    st.markdown(alpha_commentary(default_results))

    st.subheader("I. ve II. Tip Hataların Testlerdeki Anlamı")
    st.dataframe(error_table(default_results), width="stretch", hide_index=True)
    st.caption("H₀ reddedildiyse yalnızca I. Tip, reddedilemediyse yalnızca II. Tip hata yapılmış olabilir.")

    st.subheader("Gözlem Birimi Kontrolü")
    unit_df = build_unit_check(df, default_results)
    for col in ("α = 0.01", "α = 0.05", "α = 0.10"):
        unit_df[col] = unit_df[col].map(_short_decision)
    st.dataframe(
        unit_df.style.format({"Test İstatistiği": "{:.4f}", "p-değeri": "{:.6f}"}), width="stretch", hide_index=True
    )
    st.caption(
        "Her satır bir siparişin tamamı değil, bir ürün kalemidir. Kontrol satırları aynı testi farklı gözlem birimiyle tekrarlar. "
        "Sipariş başına tek satır alınınca gözlem sayısı azalır ve çok satırlı siparişlerin ağırlığı düşer."
    )

    st.subheader("Manuel Hesaplama vs. Scipy / Statsmodels Doğrulama Tablosu")
    ver_df = verify_all_tests(default_results).drop(columns=["Test Anahtarı"]).copy()
    ver_df["Yön"] = ver_df["Yön"].map(_short_direction)
    ver_short = ver_df.rename(
        columns={
            "Manuel İstatistik": "Manuel Stat",
            "Kütüphane İstatistik": "Kütüp. Stat",
            "İstatistik Farkı |Δ|": "|Δ Stat|",
            "Manuel p-değeri": "Manuel p",
            "Kütüphane p-değeri": "Kütüp. p",
            "p-değeri Farkı |Δ|": "|Δ p|",
            "Kütüphane Fonksiyonu": "Fonksiyon",
        }
    )
    st.dataframe(
        ver_short.drop(columns=["Fonksiyon"]).style.format(
            {
                "Manuel Stat": "{:.6f}",
                "Kütüp. Stat": "{:.6f}",
                "|Δ Stat|": "{:.2e}",
                "Manuel p": "{:.6f}",
                "Kütüp. p": "{:.6f}",
                "|Δ p|": "{:.2e}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    with st.expander("Doğrulamada Kullanılan Kütüphane Fonksiyonları"):
        st.dataframe(ver_short[["Test Adı", "Fonksiyon", "Doğrulama"]], width="stretch", hide_index=True)

    max_diff = float(ver_df[["İstatistik Farkı |Δ|", "p-değeri Farkı |Δ|"]].max().max())
    if (ver_df["Doğrulama"] == "Eşleşiyor").all():
        st.success(f"5 testin hepsinde manuel ve kütüphane sonuçları eşleşiyor (en büyük fark {max_diff:.2e}).")
    else:
        st.error(f"En az bir testte sonuçlar eşleşmiyor (en büyük fark {max_diff:.2e}).")


def render_plots_tab(df: pd.DataFrame, quant_stats: pd.DataFrame, default_results: Dict[str, Dict[str, Any]]) -> None:
    st.header("Görselleştirmeler (Histogram + Boxplot, Kategorik ve Teorik Dağılımlar)")

    if st.button("Tüm Grafikleri outputs/plots/ Klasörüne PNG Olarak Kaydet", type="primary"):
        saved = generate_all_plots(df, default_results, output_dir="outputs/plots")
        st.success(f"{len(saved)} adet PNG grafiği `outputs/plots/` klasörüne kaydedildi.")

    sub1, sub2, sub3 = st.tabs(
        ["Nicel Dağılımlar (Histogram + Boxplot)", "Kategorik Grafikler", "5 Test Teorik Dağılım Grafikleri"]
    )

    with sub1:
        q = quant_stats.set_index("Değişken")
        sales, ship = q.loc["Sales"], q.loc["Ship Days"]
        st.markdown(
            f"**Dağılım Yorumu:** `Sales` çarpıklığı {sales['Çarpıklık (Skew)']:.2f}; medyan (\\${sales['Medyan (Q2)']:,.2f}) "
            f"ortalamadan (\\${sales['Ortalama']:,.2f}) farklıdır. IQR yöntemine göre {int(sales['Aykırı Sayısı']):,} satır "
            f"(%{sales['Aykırı Oranı (%)']:.2f}) aykırıdır. `log(1 + Sales)` çarpıklığı {df['Log Sales'].skew():.2f} değerine getirir. "
            f"`Ship Days` çarpıklığı {ship['Çarpıklık (Skew)']:.2f}, aykırı değer sayısı {int(ship['Aykırı Sayısı'])}'dır."
        )
        col_a, col_b = st.columns(2)
        with col_a:
            fig_s = plot_hist_boxplot(df, "Sales", title="Sales ($) — Boxplot ve Histogram")
            st.pyplot(fig_s, width="stretch")
            plt.close(fig_s)
        with col_b:
            fig_sl = plot_hist_boxplot(df, "Sales", title="log(1 + Sales) — Boxplot ve Histogram", log_transform=True)
            st.pyplot(fig_sl, width="stretch")
            plt.close(fig_sl)

        for fig_n in (
            plot_hist_boxplot(df, "Ship Days", title="Kargoya Veriliş Süresi (Ship Days, gün) — Boxplot ve Histogram"),
            plot_order_time(df),
            plot_paired_difference(df),
        ):
            st.pyplot(fig_n, width="stretch")
            plt.close(fig_n)

    with sub2:
        fig_cat = plot_categorical_overview(df)
        st.pyplot(fig_cat, width="stretch")
        plt.close(fig_cat)

        fig_sub = plot_subcategory_sales(df, top_n=10)
        st.pyplot(fig_sub, width="stretch")
        plt.close(fig_sub)

    with sub3:
        st.caption("Her grafikte **α = 0.01, 0.05 ve 0.10** düzeylerinin kritik değerleri ve ret bölgeleri birlikte gösterilir.")
        for res in default_results.values():
            st.markdown(f"#### {res['test_name']} — *{res['research_question']}*")
            fig_h = plot_hypothesis_distribution(res)
            st.pyplot(fig_h, width="stretch")
            plt.close(fig_h)


def main() -> None:
    st.title("BLM2011 İstatistik ve Olasılık Hesapları — Hipotez Testleri Projesi")
    st.caption(
        "Superstore Sales (`train.csv`) veri seti üzerinde betimsel istatistikler, 5 zorunlu hipotez testi, "
        "manuel-kütüphane doğrulaması ve görselleştirmeler"
    )

    with st.sidebar:
        st.header("Ayarlar")
        alpha = st.select_slider(
            "Birincil Anlamlılık Düzeyi (α)",
            options=[0.01, 0.05, 0.10],
            value=0.05,
        )
        custom_path_input = st.text_input(
            "Özel CSV Yolu (isteğe bağlı)",
            value="",
            placeholder="data/train.csv",
            help="Boş bırakıldığında sırasıyla data/train.csv ve train.csv kullanılır.",
        ).strip()
        data_path = custom_path_input if custom_path_input else None

        st.divider()
        st.markdown(
            "**Proje Modülleri**\n"
            "- `src/preprocess.py`\n"
            "- `src/stats_manual.py`\n"
            "- `src/stats_verify.py`\n"
            "- `src/plots.py`\n"
            "- `app.py`"
        )

    try:
        bundle = load_bundle(data_path)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    df = bundle["df"]
    default_results = run_all_default_tests(df, alpha=alpha)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Veri & Betimsel", "🧪 Test Seçimi", "⚖️ Alpha Karşılaştırma", "📈 Grafikler"]
    )
    with tab1:
        render_data_and_descriptive_tab(bundle)
    with tab2:
        render_test_selection_tab(df, default_results, alpha)
    with tab3:
        render_alpha_comparison_tab(df, default_results)
    with tab4:
        render_plots_tab(df, bundle["quant_stats"], default_results)


if __name__ == "__main__":
    main()
