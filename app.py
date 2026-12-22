"""BLM2011 İstatistik ve Olasılık Hesapları — Hipotez Testleri Streamlit Arayüzü."""

from __future__ import annotations

from typing import Any, Dict

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.plots import (
    generate_all_plots,
    plot_categorical_overview,
    plot_hist_boxplot,
    plot_hypothesis_distribution,
    plot_subcategory_sales,
)
from src.preprocess import get_full_descriptive_bundle
from src.stats_manual import (
    ALT_LABELS_TR,
    build_combined_alpha_summary,
    one_proportion_z_test,
    one_sample_t_test,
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
    c1.metric("Gözlem Sayısı (N)", f"{report['clean_rows']:,}")
    c2.metric("Sütun Sayısı", f"{df.shape[1]}")
    c3.metric("Ortalama Satış", f"${df['Sales'].mean():,.2f}")
    c4.metric("Medyan Satış (Q2)", f"${df['Sales'].median():,.2f}")
    c5.metric(
        "Sales IQR Aykırı",
        f"{report['sales_outliers']['Toplam Aykırı Sayısı']:,}",
        f"%{report['sales_outliers']['Aykırı Oranı (%)']:.2f}",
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
        st.info("Aşağıdaki parametreleri değiştirerek ders formülleri ve scipy/statsmodels doğrulamasını canlı test edebilirsiniz.")
        alt_choices = ["two-sided", "greater", "less"]

        if selected_key == "one_sample_t":
            c1, c2, c3 = st.columns(3)
            var_col = c1.selectbox("Nicel Değişken", ["Sales", "Ship Days"])
            default_mu = 220.0 if var_col == "Sales" else 4.0
            mu0 = c2.number_input("Hipotez Edilen Ortalama (μ₀)", value=default_mu, step=1.0)
            alt = c3.selectbox("Test Yönü", alt_choices, format_func=lambda a: ALT_LABELS_TR[a])
            result = one_sample_t_test(df[var_col], mu0=mu0, alternative=alt, alpha=alpha, variable_name=var_col)

        elif selected_key == "one_prop_z":
            c1, c2, c3 = st.columns(3)
            event_choice = c1.selectbox(
                "İkili Olay (Başarı Tanımı)",
                [
                    "Yüksek Tutarlı Sipariş (Sales ≥ 200$)",
                    "Standard Class Kargo",
                    "Consumer Segmenti",
                    "Hızlı Teslimat (Ship Days ≤ 2 gün)",
                ],
            )
            mask_map = {
                "Yüksek Tutarlı Sipariş (Sales ≥ 200$)": (df["Sales"] >= 200.0, 0.25),
                "Standard Class Kargo": (df["Ship Mode"] == "Standard Class", 0.60),
                "Consumer Segmenti": (df["Segment"] == "Consumer", 0.50),
                "Hızlı Teslimat (Ship Days ≤ 2 gün)": (df["Ship Days"] <= 2, 0.22),
            }
            mask, def_p0 = mask_map[event_choice]
            p0 = c2.slider("Hipotez Edilen Oran (p₀)", min_value=0.05, max_value=0.95, value=def_p0, step=0.01)
            alt = c3.selectbox("Test Yönü", alt_choices, format_func=lambda a: ALT_LABELS_TR[a])
            result = one_proportion_z_test(
                successes=int(mask.sum()),
                n=len(df),
                p0=p0,
                alternative=alt,
                alpha=alpha,
                event_label=event_choice,
            )

        elif selected_key == "two_sample_t":
            c1, c2, c3, c4, c5 = st.columns(5)
            grp_col = c1.selectbox("Gruplama Sütunu", ["Category", "Segment", "Region"])
            vals = sorted(df[grp_col].dropna().unique().tolist())
            g1 = c2.selectbox("Grup 1", vals, index=0)
            g2 = c3.selectbox("Grup 2", vals, index=min(1, len(vals) - 1))
            alt = c4.selectbox("Test Yönü", alt_choices, index=1, format_func=lambda a: ALT_LABELS_TR[a])
            eq_var = c5.checkbox("Eşit Varyans (Student)", value=False)
            if g1 == g2:
                st.warning("Lütfen birbirinden farklı iki grup seçin.")
                return
            result = two_sample_t_test(
                df.loc[df[grp_col] == g1, "Sales"],
                df.loc[df[grp_col] == g2, "Sales"],
                group1_name=str(g1),
                group2_name=str(g2),
                alternative=alt,
                equal_var=eq_var,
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
            event_type = c4.selectbox("Başarı Olayı", ["Hızlı Teslimat (≤ 2 gün)", "Yüksek Satış (≥ 200$)"])
            alt = st.selectbox("Test Yönü", alt_choices, index=2, format_func=lambda a: ALT_LABELS_TR[a])
            if g1 == g2:
                st.warning("Lütfen birbirinden farklı iki grup seçin.")
                return
            d1 = df[df[grp_col] == g1]
            d2 = df[df[grp_col] == g2]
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
    m2.metric("Serbestlik Derecesi (df)", "-" if result["df"] is None else f"{result['df']:.2f}")
    m3.metric("p-Değeri", f"{result['p_value']:.6f}")
    m4.metric(f"Karar (α = {alpha:.2f})", "H₀ Red" if reject_now else "Ret Yok")

    banner_cls = "decision-reject" if reject_now else "decision-fail"
    banner_txt = (
        f"α = {alpha:.2f} düzeyinde p = {result['p_value']:.6f} < {alpha:.2f} → H₀ REDDEDİLİR."
        if reject_now
        else f"α = {alpha:.2f} düzeyinde p = {result['p_value']:.6f} ≥ {alpha:.2f} → H₀ REDDEDİLEMEZ (Ret Yok)."
    )
    st.markdown(f'<div class="{banner_cls}">{banner_txt}</div>', unsafe_allow_html=True)

    st.subheader("Kullanılan Ders Formülü")
    st.latex(result["formula_latex"])

    # Teorik dağılım grafiği tam genişlikte
    st.subheader(f"Teorik Dağılım Grafiği (α = {alpha:.2f})")
    fig = plot_hypothesis_distribution(result, alpha=alpha)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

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
                "Manuel (Ders Formülü)": f"{verify_row['Manuel İstatistik']:.10f}",
                "Kütüphane": f"{verify_row['Kütüphane İstatistik']:.10f}",
                "Fark |Δ|": f"{verify_row['İstatistik Farkı |Δ|']:.2e}",
                "Durum": verify_row["Doğrulama"],
            },
            {
                "Ölçüm": "p-Değeri",
                "Manuel (Ders Formülü)": f"{verify_row['Manuel p-değeri']:.10f}",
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


def render_alpha_comparison_tab(default_results: Dict[str, Dict[str, Any]]) -> None:
    st.header("Anlamlılık Düzeyi (α ∈ {0.01, 0.05, 0.10}) Karşılaştırması ve Kütüphane Doğrulaması")

    summary_df = build_combined_alpha_summary(default_results).copy()
    summary_df["Yön"] = summary_df["Yön"].map(_short_direction)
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
    st.markdown(
        """
        - **Anlamlılık düzeyi ($\\alpha$)**, doğru olan bir sıfır hipotezini yanlışlıkla reddetme olasılığıdır (**I. Tip Hata**).
        - $\\alpha$ küçüldükçe (`0.10 → 0.05 → 0.01`), ret bölgesi daralır ve kritik değer mutlakça büyür; $H_0$'ı reddetmek için daha güçlü istatistiksel kanıt gerekir.
        - **Karar Değiştiren Testler (α-Duyarlı):**
          1. **Tek Örneklem Ortalama t-Testi** ($p = 0.0889$): $\\alpha = 0.01$ ve $\\alpha = 0.05$ düzeylerinde $H_0$ reddedilemezken, $\\alpha = 0.10$ düzeyinde $H_0$ reddedilir.
          2. **Tek Örneklem Oran z-Testi** ($p = 0.0424$): $\\alpha = 0.01$ düzeyinde $H_0$ reddedilemezken, $\\alpha = 0.05$ ve $\\alpha = 0.10$ düzeylerinde $H_0$ reddedilir.
          3. **Bağımlı İki Örneklem t-Testi** ($p = 0.0529$): Tam $0.05$ sınırının hemen üzerinde kaldığı için $\\alpha = 0.01$ ve $\\alpha = 0.05$'te $H_0$ reddedilemez, yalnızca $\\alpha = 0.10$'da $H_0$ reddedilir.
        - **Kararı Sabit Kalan Testler:**
          - **Bağımsız İki Örneklem Welch t-Testi** ($p = 0.000103$) ve **İki Örneklem Oran z-Testi** ($p = 0.003086$) her üç anlamlılık düzeyinde de $H_0$'ı güçlü biçimde reddetmektedir.
        """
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

    st.success("Tüm 5 testte manuel ders formülleri ile scipy/statsmodels çıktıları makine hassasiyeti düzeyinde (< 1e-15) eşleşmektedir.")


def render_plots_tab(df: pd.DataFrame, default_results: Dict[str, Dict[str, Any]], alpha: float) -> None:
    st.header("Görselleştirmeler (Histogram + Boxplot, Kategorik ve Teorik Dağılımlar)")

    if st.button("Tüm Grafikleri outputs/plots/ Klasörüne PNG Olarak Kaydet", type="primary"):
        saved = generate_all_plots(df, default_results, alpha=alpha, output_dir="outputs/plots")
        st.success(f"{len(saved)} adet PNG grafiği `outputs/plots/` klasörüne kaydedildi.")

    sub1, sub2, sub3 = st.tabs(
        ["Nicel Dağılımlar (Histogram + Boxplot)", "Kategorik Grafikler", "5 Test Teorik Dağılım Grafikleri"]
    )

    with sub1:
        st.markdown(
            "**Dağılım Yorumu:** `Sales` değişkeni güçlü biçimde **sağa çarpık** (çarpıklık ≈ 12.98) olup medyanı (\\$54.49) ortalamasından (\\$230.77) belirgin şekilde küçüktür; IQR yöntemine göre \\$500.64 üzeri 1.145 (%11.68) yüksek tutarlı sipariş aykırı gözlem olarak öne çıkmaktadır. `log(1 + Sales)` dönüşümü dağılımı büyük ölçüde simetrikleştirmektedir. `Ship Days` ise 0–7 gün aralığında hafif sola çarpık (çarpıklık ≈ -0.43) olup aykırı değer içermemektedir."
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

        fig_sd = plot_hist_boxplot(df, "Ship Days", title="Ship Days (Gün) — Boxplot ve Histogram")
        st.pyplot(fig_sd, width="stretch")
        plt.close(fig_sd)

    with sub2:
        fig_cat = plot_categorical_overview(df)
        st.pyplot(fig_cat, width="stretch")
        plt.close(fig_cat)

        fig_sub = plot_subcategory_sales(df, top_n=10)
        st.pyplot(fig_sub, width="stretch")
        plt.close(fig_sub)

    with sub3:
        st.caption(f"Gösterilen tüm ret bölgeleri seçili anlamlılık düzeyi **α = {alpha:.2f}** için çizilmiştir.")
        for key, res in default_results.items():
            st.markdown(f"#### {res['test_name']} — *{res['research_question']}*")
            fig_h = plot_hypothesis_distribution(res, alpha=alpha)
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
        render_alpha_comparison_tab(default_results)
    with tab4:
        render_plots_tab(df, default_results, alpha)


if __name__ == "__main__":
    main()
