"""5 zorunlu hipotez testinin formüllerle manuel hesaplanması,
11 adımlık yapılandırılmış çıktı ve alpha in [0.01, 0.05, 0.10] karar tablosu modülü.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, t as t_dist

from src.preprocess import detect_iqr_outliers

ALPHA_LEVELS: Tuple[float, ...] = (0.01, 0.05, 0.10)

# H₀'ın test yönüne göre işareti (Hₐ: ≠, >, <)
H0_SYMBOLS = {"two-sided": "=", "greater": "≤", "less": "≥"}

ALT_LABELS_TR = {
    "two-sided": "Çift Yönlü (Two-Sided)",
    "greater": "Tek Yönlü - Sağ Kuyruk (Right-Tailed)",
    "less": "Tek Yönlü - Sol Kuyruk (Left-Tailed)",
}


def _manual_mean(arr: np.ndarray) -> float:
    return float(np.sum(arr) / len(arr))


def _manual_var(arr: np.ndarray) -> float:
    n = len(arr)
    mean_val = _manual_mean(arr)
    return float(np.sum((arr - mean_val) ** 2) / (n - 1))


def _manual_std(arr: np.ndarray) -> float:
    return math.sqrt(_manual_var(arr))


def _compute_p_value(
    stat: float,
    dist_name: str,
    alternative: str,
    df: Optional[float] = None,
) -> float:
    """Teorik dağılımdan (t veya z) p-değerini hesaplar."""
    if dist_name == "t":
        assert df is not None
        if alternative == "two-sided":
            return float(2.0 * t_dist.sf(abs(stat), df))
        if alternative == "greater":
            return float(t_dist.sf(stat, df))
        if alternative == "less":
            return float(t_dist.cdf(stat, df))
    elif dist_name == "z":
        if alternative == "two-sided":
            return float(2.0 * norm.sf(abs(stat)))
        if alternative == "greater":
            return float(norm.sf(stat))
        if alternative == "less":
            return float(norm.cdf(stat))
    raise ValueError(f"Geçersiz dağılım veya alternatif: {dist_name}, {alternative}")


def _critical_values_and_region(
    alpha: float,
    dist_name: str,
    alternative: str,
    df: Optional[float] = None,
) -> Tuple[Tuple[float, ...], str]:
    """Verilen alpha için kritik değer(ler)i ve ret bölgesi metnini döndürür."""
    sym = "t" if dist_name == "t" else "z"
    if dist_name == "t":
        assert df is not None
        ppf = lambda q: float(t_dist.ppf(q, df))
    else:
        ppf = lambda q: float(norm.ppf(q))

    if alternative == "two-sided":
        crit = ppf(1.0 - alpha / 2.0)
        return (-crit, crit), f"{sym} < {-crit:.4f} veya {sym} > {crit:.4f}"
    if alternative == "greater":
        crit = ppf(1.0 - alpha)
        return (crit,), f"{sym} > {crit:.4f}"
    if alternative == "less":
        crit = ppf(alpha)
        return (crit,), f"{sym} < {crit:.4f}"
    raise ValueError(f"Geçersiz alternatif hipotez yönü: {alternative}")


def _decide_by_critical(
    stat: float,
    crits: Tuple[float, ...],
    alternative: str,
) -> bool:
    """Kritik değer yöntemine göre H0 ret durumunu döndürür (True = H0 Red)."""
    if alternative == "two-sided":
        return stat < crits[0] or stat > crits[1]
    if alternative == "greater":
        return stat > crits[0]
    if alternative == "less":
        return stat < crits[0]
    raise ValueError(f"Geçersiz alternatif: {alternative}")


def build_alpha_decision_table(
    stat: float,
    p_value: float,
    dist_name: str,
    alternative: str,
    df: Optional[float] = None,
    alphas: Sequence[float] = ALPHA_LEVELS,
) -> pd.DataFrame:
    """alpha in [0.01, 0.05, 0.10] için kritik değer ve p-değeri karar tablosu üretir."""
    rows: List[Dict[str, Any]] = []
    for alpha in alphas:
        crits, region_str = _critical_values_and_region(alpha, dist_name, alternative, df)
        reject_crit = _decide_by_critical(stat, crits, alternative)
        reject_pval = p_value < alpha
        crit_display = (
            f"±{crits[1]:.4f}" if len(crits) == 2 else f"{crits[0]:.4f}"
        )
        rows.append(
            {
                "Alpha (α)": alpha,
                "Kritik Değer": crit_display,
                "Ret Bölgesi": region_str,
                "Test İstatistiği": round(stat, 6),
                "p-değeri": round(p_value, 6),
                "Kritik Değer Kararı": "H₀ Red" if reject_crit else "H₀ Reddedilemez",
                "p-değeri Kararı": "H₀ Red" if reject_pval else "H₀ Reddedilemez",
                "Yöntemler Uyumlu": "Evet" if reject_crit == reject_pval else "Hayır",
                "reject": bool(reject_pval),
                "critical_values": crits,
            }
        )
    return pd.DataFrame(rows)


def format_df(df: float) -> str:
    """Serbestlik derecesi: tam sayıysa ondalıksız, değilse iki basamak."""
    return f"{df:.0f}" if float(df).is_integer() else f"{df:.2f}"


def _shape_text(values: Sequence[float] | pd.Series, label: str) -> str:
    """Dağılım özeti: çarpıklık, IQR aykırı değerleri ve Merkezi Limit Teoremi (CLT)."""
    s = pd.Series(values)
    clt = (
        f"n = {len(s):,} yeterince büyük olduğundan Merkezi Limit Teoremi (CLT) gereği ortalamanın dağılımı yaklaşık normal kabul edilir."
        if len(s) >= 30
        else f"n = {len(s)} küçük olduğundan kitlenin normal dağıldığı varsayılır."
    )
    return f"{label}: çarpıklık = {s.skew():.3f}, IQR aykırı gözlem = {detect_iqr_outliers(s)['Toplam Aykırı Sayısı']:,}. {clt}"


def _normal_approx_text(counts: Dict[str, float]) -> str:
    """Oran testlerinin normal yaklaşım koşulu: beklenen sayıların tümü ≥ 5."""
    ok = "SAĞLANIYOR" if min(counts.values()) >= 5 else "SAĞLANMIYOR"
    return "Normal yaklaşım koşulu (tümü ≥ 5): " + ", ".join(f"{k} = {v:,.1f}" for k, v in counts.items()) + f" → {ok}."


def _build_11_steps(
    research_question: str,
    h0_text: str,
    ha_text: str,
    alternative: str,
    test_name: str,
    selection_reason: str,
    assumptions_text: str,
    alpha: float,
    stat_label: str,
    stat: float,
    formula_calc_text: str,
    df: Optional[float],
    dist_name: str,
    p_value: float,
    alpha_table: pd.DataFrame,
    domain_interpretation_reject: str,
    domain_interpretation_fail: str,
) -> List[Dict[str, Any]]:
    """BLM2011 proje yönergesindeki tam 11 adımlık yapılandırılmış çıktıyı oluşturur."""
    crits, region_str = _critical_values_and_region(alpha, dist_name, alternative, df)
    reject_crit = _decide_by_critical(stat, crits, alternative)
    reject_pval = p_value < alpha
    decision_label = "H₀ REDDEDİLİR" if reject_pval else "H₀ REDDEDİLEMEZ"
    df_txt = f", serbestlik derecesi (df) = {format_df(df)}" if df is not None else ""
    crit_txt = f"±{crits[1]:.4f}" if len(crits) == 2 else f"{crits[0]:.4f}"

    alpha_summary_parts = [
        f"α={row['Alpha (α)']:.2f}: {row['p-değeri Kararı']}"
        for _, row in alpha_table.iterrows()
    ]
    alpha_summary = " | ".join(alpha_summary_parts)

    interpretation = (
        domain_interpretation_reject if reject_pval else domain_interpretation_fail
    )

    return [
        {
            "step_no": 1,
            "title": "Araştırma Sorusunun Oluşturulması",
            "content": research_question,
        },
        {
            "step_no": 2,
            "title": "Sıfır (H₀) ve Alternatif (Hₐ) Hipotezlerin Belirlenmesi",
            "content": f"H₀: {h0_text}\nHₐ: {ha_text}",
        },
        {
            "step_no": 3,
            "title": "Testin Yönünün Belirtilmesi",
            "content": ALT_LABELS_TR[alternative],
        },
        {
            "step_no": 4,
            "title": "Uygun Hipotez Testinin Seçilmesi ve Gerekçesi",
            "content": f"Seçilen Test: {test_name}\nGerekçe: {selection_reason}",
        },
        {
            "step_no": 5,
            "title": "Hipotez Testi Varsayımlarının İncelenmesi",
            "content": assumptions_text,
        },
        {
            "step_no": 6,
            "title": "Anlamlılık Düzeyinin Belirlenmesi",
            "content": (
                f"Seçili birincil anlamlılık düzeyi: α = {alpha:.2f}. "
                "Karşılaştırmalı analiz kapsamında α ∈ {0.01, 0.05, 0.10} düzeylerinin tamamı değerlendirilmiştir."
            ),
        },
        {
            "step_no": 7,
            "title": "Test İstatistiğinin Hesaplanması (Manuel Formül)",
            "content": f"{formula_calc_text}\nHesaplanan Test İstatistiği: {stat_label} = {stat:.6f}{df_txt}",
        },
        {
            "step_no": 8,
            "title": "Kritik Değerler ve Ret Bölgelerinin Belirlenmesi",
            "content": (
                f"α = {alpha:.2f} düzeyinde ({'t-dağılımı' if dist_name == 't' else 'Standart Normal Z-dağılımı'}{df_txt}):\n"
                f"Kritik Değer: {crit_txt}\n"
                f"Ret Bölgesi: {region_str}"
            ),
        },
        {
            "step_no": 9,
            "title": "p-Değerinin Hesaplanması",
            "content": f"Hesaplanan p-değeri = {p_value:.6f} ({p_value:.4e})",
        },
        {
            "step_no": 10,
            "title": "Kritik Değer ve p-Değeri Yöntemleriyle İstatistiksel Karar",
            "content": (
                f"• Kritik Değer Yöntemi (α = {alpha:.2f}): {stat_label} = {stat:.4f} değeri ret bölgesinin "
                f"{'içinde' if reject_crit else 'dışında'} olduğundan → {'H₀ Red' if reject_crit else 'H₀ Reddedilemez'}.\n"
                f"• p-Değeri Yöntemi (α = {alpha:.2f}): p = {p_value:.6f} {'<' if reject_pval else '≥'} {alpha:.2f} "
                f"olduğundan → {'H₀ Red' if reject_pval else 'H₀ Reddedilemez'}.\n"
                f"• Sonuç ({alpha:.2f}): {decision_label}.\n"
                f"• Tüm α Karşılaştırması: {alpha_summary}"
            ),
        },
        {
            "step_no": 11,
            "title": "Sonuçların Araştırma Sorusu Kapsamında Yorumlanması",
            "content": interpretation,
        },
    ]


# =============================================================================
# 1. TEK ÖRNEKLEM ORTALAMA T-TESTİ (One-Sample T-Test)
# =============================================================================
def one_sample_t_test(
    sample: Sequence[float] | pd.Series,
    mu0: float,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    variable_name: str = "Sales",
    research_question: Optional[str] = None,
) -> Dict[str, Any]:
    """Tek örneklem ortalama t-testini formülle hesaplar."""
    arr = np.asarray(pd.Series(sample).dropna(), dtype=float)
    n = len(arr)
    if n < 2:
        raise ValueError("Tek örneklem t-testi için en az 2 gözlem gereklidir.")

    x_bar = _manual_mean(arr)
    s2 = _manual_var(arr)
    s = math.sqrt(s2)
    se = s / math.sqrt(n)
    t_stat = (x_bar - mu0) / se
    df = float(n - 1)
    p_value = _compute_p_value(t_stat, "t", alternative, df)
    alpha_table = build_alpha_decision_table(t_stat, p_value, "t", alternative, df)

    alt_symbol = {"two-sided": "≠", "greater": ">", "less": "<"}[alternative]
    h0_text = f"μ {H0_SYMBOLS[alternative]} {mu0:g} ({variable_name} kitle ortalaması {mu0:g} " + {
        "two-sided": "değerine eşittir)",
        "greater": "değerinden büyük değildir)",
        "less": "değerinden küçük değildir)",
    }[alternative]
    ha_text = f"μ {alt_symbol} {mu0:g}"

    rq = research_question or (
        f"Veri setindeki {variable_name} değişkeninin kitle ortalaması {mu0:g} değerinden "
        f"{'farklı mıdır' if alternative == 'two-sided' else ('daha büyük müdür' if alternative == 'greater' else 'daha küçük müdür')}?"
    )
    reason = (
        "Tek bir nicel değişkenin örneklem ortalaması bilinen/hipotez edilen bir hedef değer (μ₀) ile "
        "karşılaştırılmakta olup kitle standart sapması (σ) bilinmediğinden örneklem standart sapması (s) "
        "kullanılarak Tek Örneklem Ortalama t-Testi seçilmiştir."
    )
    assumptions = (
        f"1) Gözlemler bağımsız kabul edilmiştir.\n"
        f"2) Dağılım: {_shape_text(arr, variable_name)}"
    )
    if arr.min() >= 0:
        log_skew = pd.Series(np.log1p(arr)).skew()
        assumptions += f"\n3) log(1 + x) dönüşümü sonrası çarpıklık = {log_skew:.3f}; test özgün birimlerle yapılmıştır."
    formula_calc = (
        f"Formül: t = (x̄ - μ₀) / (s / √n)\n"
        f"n = {n:,}, x̄ = {x_bar:.4f}, s = {s:.4f}, SE = {se:.6f}, μ₀ = {mu0:g}\n"
        f"t = ({x_bar:.4f} - {mu0:g}) / ({s:.4f} / √{n}) = {t_stat:.6f}"
    )

    interp_reject = (
        f"α = {alpha:.2f} anlamlılık düzeyinde sıfır hipotezi reddedilmiştir (t = {t_stat:.4f}, p = {p_value:.6f}). "
        f"Örneklem ortalaması (x̄ = {x_bar:.2f}), test edilen μ₀ = {mu0:g} değerinden istatistiksel olarak "
        f"anlamlı düzeyde {'farklıdır' if alternative == 'two-sided' else ('daha yüksektir' if alternative == 'greater' else 'daha düşüktür')}."
    )
    interp_fail = (
        f"α = {alpha:.2f} anlamlılık düzeyinde sıfır hipotezi reddedilememiştir (t = {t_stat:.4f}, p = {p_value:.6f}). "
        f"Örneklem ortalaması (x̄ = {x_bar:.2f}) ile μ₀ = {mu0:g} arasındaki farkın rastgele örnekleme "
        "hatasından kaynaklanmadığını söylemek için yeterli istatistiksel kanıt bulunamamıştır."
    )

    steps = _build_11_steps(
        research_question=rq,
        h0_text=h0_text,
        ha_text=ha_text,
        alternative=alternative,
        test_name="Tek Örneklem Ortalama t-Testi (One-Sample T-Test)",
        selection_reason=reason,
        assumptions_text=assumptions,
        alpha=alpha,
        stat_label="t",
        stat=t_stat,
        formula_calc_text=formula_calc,
        df=df,
        dist_name="t",
        p_value=p_value,
        alpha_table=alpha_table,
        domain_interpretation_reject=interp_reject,
        domain_interpretation_fail=interp_fail,
    )

    return {
        "test_key": "one_sample_t",
        "test_name": "Tek Örneklem Ortalama t-Testi",
        "test_name_en": "One-Sample T-Test",
        "distribution": "t",
        "alternative": alternative,
        "alpha": alpha,
        "statistic": t_stat,
        "df": df,
        "p_value": p_value,
        "h0": h0_text,
        "ha": ha_text,
        "research_question": rq,
        "formula_latex": r"t = \frac{\bar{x} - \mu_0}{s / \sqrt{n}}, \quad df = n - 1",
        "sample_summary": {
            "n": n,
            "mean": x_bar,
            "var": s2,
            "std": s,
            "se": se,
            "mu0": mu0,
        },
        "alpha_table": alpha_table,
        "steps": steps,
        "raw_inputs": {"sample": arr, "mu0": mu0, "alternative": alternative},
    }


# =============================================================================
# 2. TEK ÖRNEKLEM ORAN Z-TESTİ (One-Proportion Z-Test)
# =============================================================================
def one_proportion_z_test(
    successes: int,
    n: int,
    p0: float,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    event_label: str = "Yüksek Tutarlı Satır (Sales ≥ 200$)",
    research_question: Optional[str] = None,
) -> Dict[str, Any]:
    """Tek örneklem oran z-testini formülle (σ_p̂ = sqrt(p₀q₀/n)) hesaplar."""
    if n <= 0 or not (0.0 < p0 < 1.0):
        raise ValueError("n > 0 ve 0 < p0 < 1 olmalıdır.")
    if successes < 0 or successes > n:
        raise ValueError("Başarı sayısı 0 ile n arasında olmalıdır.")

    p_hat = successes / n
    se0 = math.sqrt(p0 * (1.0 - p0) / n)
    z_stat = (p_hat - p0) / se0
    p_value = _compute_p_value(z_stat, "z", alternative)
    alpha_table = build_alpha_decision_table(z_stat, p_value, "z", alternative)

    np0 = n * p0
    nq0 = n * (1.0 - p0)
    alt_symbol = {"two-sided": "≠", "greater": ">", "less": "<"}[alternative]
    h0_text = f"p {H0_SYMBOLS[alternative]} {p0:.4g} ({event_label} kitle oranı %{p0*100:.1f} " + {
        "two-sided": "değerine eşittir)",
        "greater": "değerinden büyük değildir)",
        "less": "değerinden küçük değildir)",
    }[alternative]
    ha_text = f"p {alt_symbol} {p0:.4g}"

    rq = research_question or (
        f"Veri setindeki '{event_label}' oranı %{p0*100:.1f} değerinden "
        f"{'farklı mıdır' if alternative == 'two-sided' else ('daha büyük müdür' if alternative == 'greater' else 'daha küçük müdür')}?"
    )
    reason = (
        "İkili (başarı/başarısızlık) bir kategorik olayın kitle oranının (p) belirli bir referans oran (p₀) "
        "ile karşılaştırılması amaçlandığından ve normal yaklaşım koşulları sağlandığından Tek Örneklem Oran z-Testi seçilmiştir."
    )
    assumptions = (
        f"1) Her gözlem iki sonuçludur ('{event_label}' koşulunu sağlar veya sağlamaz) ve gözlemler bağımsız kabul edilmiştir.\n"
        f"2) {_normal_approx_text({'n·p₀': np0, 'n·q₀': nq0})}"
    )
    formula_calc = (
        f"Formül: z = (p̂ - p₀) / σ_p̂,  σ_p̂ = √(p₀q₀ / n),  q₀ = 1 - p₀\n"
        f"x = {successes:,}, n = {n:,}, p̂ = {p_hat:.6f}, p₀ = {p0:.4g}, σ_p̂ = {se0:.6f}\n"
        f"z = ({p_hat:.6f} - {p0:.4g}) / {se0:.6f} = {z_stat:.6f}"
    )

    interp_reject = (
        f"α = {alpha:.2f} anlamlılık düzeyinde H₀ reddedilmiştir (z = {z_stat:.4f}, p = {p_value:.6f}). "
        f"'{event_label}' gözlenen oranı (%{p_hat*100:.2f}), hipotez edilen %{p0*100:.1f} oranından "
        "istatistiksel olarak anlamlı düzeyde ayrılmaktadır."
    )
    interp_fail = (
        f"α = {alpha:.2f} anlamlılık düzeyinde H₀ reddedilememiştir (z = {z_stat:.4f}, p = {p_value:.6f}). "
        f"Gözlenen %{p_hat*100:.2f} oranı ile %{p0*100:.1f} arasındaki fark istatistiksel olarak anlamlı değildir."
    )

    steps = _build_11_steps(
        research_question=rq,
        h0_text=h0_text,
        ha_text=ha_text,
        alternative=alternative,
        test_name="Tek Örneklem Oran z-Testi (One-Proportion Z-Test)",
        selection_reason=reason,
        assumptions_text=assumptions,
        alpha=alpha,
        stat_label="z",
        stat=z_stat,
        formula_calc_text=formula_calc,
        df=None,
        dist_name="z",
        p_value=p_value,
        alpha_table=alpha_table,
        domain_interpretation_reject=interp_reject,
        domain_interpretation_fail=interp_fail,
    )

    return {
        "test_key": "one_prop_z",
        "test_name": "Tek Örneklem Oran z-Testi",
        "test_name_en": "One-Proportion Z-Test",
        "distribution": "z",
        "alternative": alternative,
        "alpha": alpha,
        "statistic": z_stat,
        "df": None,
        "p_value": p_value,
        "h0": h0_text,
        "ha": ha_text,
        "research_question": rq,
        "formula_latex": r"z = \frac{\hat{p} - p_0}{\sigma_{\hat{p}}}, \quad \sigma_{\hat{p}} = \sqrt{\frac{p_0 q_0}{n}}, \quad q_0 = 1 - p_0",
        "sample_summary": {
            "x": successes,
            "n": n,
            "p_hat": p_hat,
            "p0": p0,
            "se0": se0,
            "np0": np0,
            "nq0": nq0,
        },
        "alpha_table": alpha_table,
        "steps": steps,
        "raw_inputs": {
            "successes": int(successes),
            "n": int(n),
            "p0": float(p0),
            "alternative": alternative,
        },
    }


# =============================================================================
# 3. BAĞIMSIZ İKİ ÖRNEKLEM ORTALAMA T-TESTİ (Independent Two-Sample T-Test)
# =============================================================================
def two_sample_t_test(
    sample1: Sequence[float] | pd.Series,
    sample2: Sequence[float] | pd.Series,
    group1_name: str = "Technology",
    group2_name: str = "Furniture",
    alternative: str = "greater",
    alpha: float = 0.05,
    variable_name: str = "Sales",
    research_question: Optional[str] = None,
) -> Dict[str, Any]:
    """Bağımsız iki örneklem ortalama t-testini formülle hesaplar (s₁² ve s₂² ayrı kullanılır)."""
    arr1 = np.asarray(pd.Series(sample1).dropna(), dtype=float)
    arr2 = np.asarray(pd.Series(sample2).dropna(), dtype=float)
    n1, n2 = len(arr1), len(arr2)
    if n1 < 2 or n2 < 2:
        raise ValueError("Her iki grupta en az 2 gözlem bulunmalıdır.")

    m1, m2 = _manual_mean(arr1), _manual_mean(arr2)
    v1, v2 = _manual_var(arr1), _manual_var(arr2)
    s1, s2 = math.sqrt(v1), math.sqrt(v2)

    a1, a2 = v1 / n1, v2 / n2
    se = math.sqrt(a1 + a2)
    df = (a1 + a2) ** 2 / (a1**2 / (n1 - 1) + a2**2 / (n2 - 1))
    formula_latex = (
        r"t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}}}, \quad "
        r"df = \frac{\left(\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}\right)^2}"
        r"{\frac{(s_1^2/n_1)^2}{n_1-1} + \frac{(s_2^2/n_2)^2}{n_2-1}}"
    )
    formula_calc = (
        f"Formül: t = (x̄₁ - x̄₂) / √(s₁²/n₁ + s₂²/n₂),  df = (s₁²/n₁ + s₂²/n₂)² / [(s₁²/n₁)²/(n₁ - 1) + (s₂²/n₂)²/(n₂ - 1)]\n"
        f"Grup 1 ({group1_name}): n₁ = {n1:,}, x̄₁ = {m1:.4f}, s₁ = {s1:.4f}\n"
        f"Grup 2 ({group2_name}): n₂ = {n2:,}, x̄₂ = {m2:.4f}, s₂ = {s2:.4f}\n"
        f"s₁²/n₁ = {a1:.4f}, s₂²/n₂ = {a2:.4f}, SE = {se:.6f}, df = {format_df(df)}\n"
        f"t = ({m1:.4f} - {m2:.4f}) / {se:.6f} = {(m1 - m2) / se:.6f}"
    )

    t_stat = (m1 - m2) / se
    p_value = _compute_p_value(t_stat, "t", alternative, df)
    alpha_table = build_alpha_decision_table(t_stat, p_value, "t", alternative, df)

    alt_symbol = {"two-sided": "≠", "greater": ">", "less": "<"}[alternative]
    h0_text = f"μ₁ {H0_SYMBOLS[alternative]} μ₂ ({group1_name} grubunun ortalama {variable_name} değeri {group2_name} grubununkinden " + {
        "two-sided": "farklı değildir)",
        "greater": "yüksek değildir)",
        "less": "düşük değildir)",
    }[alternative]
    ha_text = f"μ₁ {alt_symbol} μ₂"

    rq = research_question or (
        f"{group1_name} grubunun ortalama {variable_name} değeri, {group2_name} grubundan "
        f"{'farklı mıdır' if alternative == 'two-sided' else ('daha yüksek midir' if alternative == 'greater' else 'daha düşük müdür')}?"
    )
    reason = (
        f"Birbirinden bağımsız iki grubun ({group1_name} ve {group2_name}) {variable_name} ortalamaları karşılaştırılmaktadır. "
        "Kitle standart sapmaları bilinmediği için örneklem varyansları (s₁², s₂²) ile Bağımsız İki Örneklem Ortalama t-Testi seçilmiştir."
    )
    assumptions = (
        f"1) Bağımsızlık: {group1_name} (n₁ = {n1:,}) ve {group2_name} (n₂ = {n2:,}) bağımsız kabul edilmiştir.\n"
        f"2) Varyanslar: Kitle varyansları bilinmemektedir; iki örneklem varyansı (s₁², s₂²) ayrı ayrı kullanılmıştır.\n"
        f"3) Dağılım:\n"
        f"   • {_shape_text(arr1, group1_name)}\n"
        f"   • {_shape_text(arr2, group2_name)}"
    )

    interp_reject = (
        f"α = {alpha:.2f} anlamlılık düzeyinde H₀ reddedilmiştir (t = {t_stat:.4f}, df = {format_df(df)}, p = {p_value:.6f}). "
        f"{group1_name} grubunun ortalaması ({m1:.2f}) ile {group2_name} grubunun ortalaması ({m2:.2f}) arasındaki "
        f"{m1 - m2:+.2f} birimlik fark istatistiksel olarak anlamlıdır."
    )
    interp_fail = (
        f"α = {alpha:.2f} anlamlılık düzeyinde H₀ reddedilememiştir (t = {t_stat:.4f}, df = {format_df(df)}, p = {p_value:.6f}). "
        f"{group1_name} ({m1:.2f}) ve {group2_name} ({m2:.2f}) grupları arasında istatistiksel olarak anlamlı fark bulunamamıştır."
    )

    steps = _build_11_steps(
        research_question=rq,
        h0_text=h0_text,
        ha_text=ha_text,
        alternative=alternative,
        test_name="Bağımsız İki Örneklem Ortalama t-Testi",
        selection_reason=reason,
        assumptions_text=assumptions,
        alpha=alpha,
        stat_label="t",
        stat=t_stat,
        formula_calc_text=formula_calc,
        df=df,
        dist_name="t",
        p_value=p_value,
        alpha_table=alpha_table,
        domain_interpretation_reject=interp_reject,
        domain_interpretation_fail=interp_fail,
    )

    return {
        "test_key": "two_sample_t",
        "test_name": "Bağımsız İki Örneklem t-Testi",
        "test_name_en": "Independent Two-Sample T-Test",
        "distribution": "t",
        "alternative": alternative,
        "alpha": alpha,
        "statistic": t_stat,
        "df": df,
        "p_value": p_value,
        "h0": h0_text,
        "ha": ha_text,
        "research_question": rq,
        "formula_latex": formula_latex,
        "sample_summary": {
            "group1": group1_name,
            "group2": group2_name,
            "n1": n1,
            "n2": n2,
            "mean1": m1,
            "mean2": m2,
            "std1": s1,
            "std2": s2,
            "diff": m1 - m2,
            "se": se,
        },
        "alpha_table": alpha_table,
        "steps": steps,
        "raw_inputs": {
            "sample1": arr1,
            "sample2": arr2,
            "alternative": alternative,
        },
    }


# =============================================================================
# 4. BAĞIMLI İKİ ÖRNEKLEM ORTALAMA T-TESTİ (Paired-Sample T-Test)
# =============================================================================
def paired_t_test(
    after_values: Sequence[float] | pd.Series,
    before_values: Sequence[float] | pd.Series,
    after_label: str = "2018 Yıllık Müşteri Harcaması",
    before_label: str = "2017 Yıllık Müşteri Harcaması",
    alternative: str = "greater",
    alpha: float = 0.05,
    research_question: Optional[str] = None,
) -> Dict[str, Any]:
    """Bağımlı (eşleştirilmiş) iki örneklem ortalama t-testini formülle hesaplar."""
    paired_df = pd.DataFrame({"after": after_values, "before": before_values}).dropna()
    arr_after = paired_df["after"].to_numpy(dtype=float)
    arr_before = paired_df["before"].to_numpy(dtype=float)
    n = len(arr_after)
    if n < 2:
        raise ValueError("Bağımlı t-testi için en az 2 eşleştirilmiş gözlem gereklidir.")

    diffs = arr_after - arr_before
    d_bar = _manual_mean(diffs)
    sd2 = _manual_var(diffs)
    sd = math.sqrt(sd2)
    se_d = sd / math.sqrt(n)
    t_stat = d_bar / se_d
    df = float(n - 1)
    p_value = _compute_p_value(t_stat, "t", alternative, df)
    alpha_table = build_alpha_decision_table(t_stat, p_value, "t", alternative, df)

    m_after = _manual_mean(arr_after)
    m_before = _manual_mean(arr_before)
    alt_symbol = {"two-sided": "≠", "greater": ">", "less": "<"}[alternative]
    h0_text = f"μ_d {H0_SYMBOLS[alternative]} 0 ({after_label} ile {before_label} arasındaki ortalama fark " + {
        "two-sided": "sıfırdır)",
        "greater": "pozitif değildir)",
        "less": "negatif değildir)",
    }[alternative]
    ha_text = f"μ_d {alt_symbol} 0 (d = {after_label} - {before_label})"

    rq = research_question or (
        f"Aynı müşteriler için {after_label} ile {before_label} değerleri karşılaştırıldığında ortalama fark "
        f"{'sıfırdan farklı mıdır' if alternative == 'two-sided' else ('pozitif yönde artmış mıdır' if alternative == 'greater' else 'negatif yönde azalmış mıdır')}?"
    )
    reason = (
        f"Aynı gözlem birimlerinin (ortak Customer ID, n = {n:,} müşteri) iki farklı dönemdeki ölçümleri "
        "karşılaştırıldığı için gözlemler eşleştirilmiştir (bağımlı). Bu nedenle fark serisi (dᵢ = x_sonra,i - x_önce,i) "
        "üzerinden Bağımlı İki Örneklem Ortalama t-Testi uygulanmıştır."
    )
    assumptions = (
        f"1) Her çift aynı müşterinin iki dönemdeki ölçümüdür; müşteriler birbirinden bağımsız kabul edilmiştir (n = {n:,} çift).\n"
        f"2) Dağılım: {_shape_text(diffs, 'Fark serisi (d)')}"
    )
    formula_calc = (
        f"Formül: t = (x̄_d - μ_d,0) / (s_d / √n),  μ_d,0 = 0,   dᵢ = x_sonra,i - x_önce,i\n"
        f"n = {n:,}, x̄_sonra = {m_after:.4f}, x̄_önce = {m_before:.4f}\n"
        f"x̄_d = {d_bar:.4f}, s_d = {sd:.4f}, SE_d = {se_d:.6f}, df = {df:.0f}\n"
        f"t = {d_bar:.4f} / ({sd:.4f} / √{n}) = {t_stat:.6f}"
    )

    interp_reject = (
        f"α = {alpha:.2f} anlamlılık düzeyinde H₀ reddedilmiştir (t = {t_stat:.4f}, df = {int(df)}, p = {p_value:.6f}). "
        f"Aynı müşteriler için {after_label} ortalaması ({m_after:.2f}) ile {before_label} ortalaması ({m_before:.2f}) "
        f"arasındaki x̄_d = {d_bar:+.2f} farkı istatistiksel olarak anlamlıdır."
    )
    interp_fail = (
        f"α = {alpha:.2f} anlamlılık düzeyinde H₀ reddedilememiştir (t = {t_stat:.4f}, df = {int(df)}, p = {p_value:.6f}). "
        f"Ortalama fark x̄_d = {d_bar:+.2f} gözlemlenmiş olsa da bu değişim α = {alpha:.2f} düzeyinde istatistiksel "
        "olarak anlamlı bulunmamıştır."
    )

    steps = _build_11_steps(
        research_question=rq,
        h0_text=h0_text,
        ha_text=ha_text,
        alternative=alternative,
        test_name="Bağımlı İki Örneklem Ortalama t-Testi (Paired-Sample T-Test)",
        selection_reason=reason,
        assumptions_text=assumptions,
        alpha=alpha,
        stat_label="t",
        stat=t_stat,
        formula_calc_text=formula_calc,
        df=df,
        dist_name="t",
        p_value=p_value,
        alpha_table=alpha_table,
        domain_interpretation_reject=interp_reject,
        domain_interpretation_fail=interp_fail,
    )

    return {
        "test_key": "paired_t",
        "test_name": "Bağımlı İki Örneklem t-Testi",
        "test_name_en": "Paired-Sample T-Test",
        "distribution": "t",
        "alternative": alternative,
        "alpha": alpha,
        "statistic": t_stat,
        "df": df,
        "p_value": p_value,
        "h0": h0_text,
        "ha": ha_text,
        "research_question": rq,
        "formula_latex": r"t = \frac{\bar{x}_d - \mu_{d,0}}{s_d / \sqrt{n}}, \quad d_i = x_{i,\text{sonra}} - x_{i,\text{önce}}, \quad df = n - 1",
        "sample_summary": {
            "n_pairs": n,
            "after_label": after_label,
            "before_label": before_label,
            "mean_after": m_after,
            "mean_before": m_before,
            "mean_diff": d_bar,
            "std_diff": sd,
            "se_diff": se_d,
        },
        "alpha_table": alpha_table,
        "steps": steps,
        "raw_inputs": {
            "sample1": arr_after,
            "sample2": arr_before,
            "alternative": alternative,
        },
    }


# =============================================================================
# 5. İKİ ÖRNEKLEM ORAN Z-TESTİ (Two-Proportion Z-Test)
# =============================================================================
def two_proportion_z_test(
    x1: int,
    n1: int,
    x2: int,
    n2: int,
    group1_name: str = "Corporate",
    group2_name: str = "Consumer",
    event_label: str = "Hızlı Kargolama (Ship Days ≤ 2 gün)",
    alternative: str = "less",
    alpha: float = 0.05,
    research_question: Optional[str] = None,
) -> Dict[str, Any]:
    """İki örneklem oran z-testini havuzlanmış oran formülüyle hesaplar."""
    if n1 <= 0 or n2 <= 0:
        raise ValueError("Örneklem büyüklükleri pozitif olmalıdır.")
    if not (0 <= x1 <= n1 and 0 <= x2 <= n2):
        raise ValueError("Başarı sayıları geçerli aralıkta olmalıdır.")

    p1 = x1 / n1
    p2 = x2 / n2
    p_pool = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    if se == 0:
        raise ValueError("Havuzlanmış standart hata sıfır; z-istatistiği tanımsız.")

    z_stat = (p1 - p2) / se
    p_value = _compute_p_value(z_stat, "z", alternative)
    alpha_table = build_alpha_decision_table(z_stat, p_value, "z", alternative)

    alt_symbol = {"two-sided": "≠", "greater": ">", "less": "<"}[alternative]
    h0_text = f"p₁ {H0_SYMBOLS[alternative]} p₂ ({group1_name} grubunun '{event_label}' oranı {group2_name} grubununkinden " + {
        "two-sided": "farklı değildir)",
        "greater": "yüksek değildir)",
        "less": "düşük değildir)",
    }[alternative]
    ha_text = f"p₁ {alt_symbol} p₂"

    rq = research_question or (
        f"{group1_name} grubundaki '{event_label}' oranı, {group2_name} grubundaki orandan "
        f"{'farklı mıdır' if alternative == 'two-sided' else ('daha yüksek midir' if alternative == 'greater' else 'daha düşük müdür')}?"
    )
    reason = (
        f"Bağımsız iki grupta ({group1_name} ve {group2_name}) ikili bir kategorik olayın ('{event_label}') "
        "gerçekleşme oranları karşılaştırıldığından ve havuzlanmış normal yaklaşım koşulları sağlandığından "
        "İki Örneklem Oran z-Testi seçilmiştir."
    )
    counts = {
        "n₁·p_c": n1 * p_pool,
        "n₂·p_c": n2 * p_pool,
        "n₁·(1 - p_c)": n1 * (1.0 - p_pool),
        "n₂·(1 - p_c)": n2 * (1.0 - p_pool),
    }
    assumptions = (
        f"1) {group1_name} (n₁ = {n1:,}) ve {group2_name} (n₂ = {n2:,}) bağımsız kabul edilmiştir.\n"
        f"2) Ortak oran p_c = {p_pool:.4f}. {_normal_approx_text(counts)}"
    )
    formula_calc = (
        f"Formül: z = (p̂₁ - p̂₂) / √[p_c(1 - p_c)(1/n₁ + 1/n₂)],  p_c = (x₁ + x₂) / (n₁ + n₂)\n"
        f"Grup 1 ({group1_name}): x₁ = {x1:,}, n₁ = {n1:,}, p̂₁ = {p1:.6f}\n"
        f"Grup 2 ({group2_name}): x₂ = {x2:,}, n₂ = {n2:,}, p̂₂ = {p2:.6f}\n"
        f"Havuzlanmış p_c = {p_pool:.6f}, SE = {se:.6f}\n"
        f"z = ({p1:.6f} - {p2:.6f}) / {se:.6f} = {z_stat:.6f}"
    )

    interp_reject = (
        f"α = {alpha:.2f} anlamlılık düzeyinde H₀ reddedilmiştir (z = {z_stat:.4f}, p = {p_value:.6f}). "
        f"{group1_name} grubundaki '{event_label}' oranı (%{p1*100:.2f}), {group2_name} grubundaki orandan "
        f"(%{p2*100:.2f}) istatistiksel olarak anlamlı düzeyde "
        f"{'farklıdır' if alternative == 'two-sided' else ('daha yüksektir' if alternative == 'greater' else 'daha düşüktür')}."
    )
    interp_fail = (
        f"α = {alpha:.2f} anlamlılık düzeyinde H₀ reddedilememiştir (z = {z_stat:.4f}, p = {p_value:.6f}). "
        f"{group1_name} (%{p1*100:.2f}) ve {group2_name} (%{p2*100:.2f}) gruplarının oranları arasındaki fark "
        "istatistiksel olarak anlamlı değildir."
    )

    steps = _build_11_steps(
        research_question=rq,
        h0_text=h0_text,
        ha_text=ha_text,
        alternative=alternative,
        test_name="İki Örneklem Oran z-Testi (Two-Proportion Z-Test)",
        selection_reason=reason,
        assumptions_text=assumptions,
        alpha=alpha,
        stat_label="z",
        stat=z_stat,
        formula_calc_text=formula_calc,
        df=None,
        dist_name="z",
        p_value=p_value,
        alpha_table=alpha_table,
        domain_interpretation_reject=interp_reject,
        domain_interpretation_fail=interp_fail,
    )

    return {
        "test_key": "two_prop_z",
        "test_name": "İki Örneklem Oran z-Testi",
        "test_name_en": "Two-Proportion Z-Test",
        "distribution": "z",
        "alternative": alternative,
        "alpha": alpha,
        "statistic": z_stat,
        "df": None,
        "p_value": p_value,
        "h0": h0_text,
        "ha": ha_text,
        "research_question": rq,
        "formula_latex": (
            r"z = \frac{\hat{p}_1 - \hat{p}_2}{\sqrt{p_c(1-p_c)\left(\frac{1}{n_1}+\frac{1}{n_2}\right)}}, "
            r"\quad p_c = \frac{x_1 + x_2}{n_1 + n_2}"
        ),
        "sample_summary": {
            "group1": group1_name,
            "group2": group2_name,
            "x1": x1,
            "n1": n1,
            "p1": p1,
            "x2": x2,
            "n2": n2,
            "p2": p2,
            "p_pool": p_pool,
            "se": se,
            "diff": p1 - p2,
        },
        "alpha_table": alpha_table,
        "steps": steps,
        "raw_inputs": {
            "x1": int(x1),
            "n1": int(n1),
            "x2": int(x2),
            "n2": int(n2),
            "alternative": alternative,
        },
    }


# =============================================================================
# VARSAYILAN 5 ZORUNLU ARAŞTIRMA SORUSU
# =============================================================================
def prepare_paired_customer_sales(
    df: pd.DataFrame,
    year_before: int = 2017,
    year_after: int = 2018,
    agg: str = "sum",
) -> pd.DataFrame:
    """İki farklı yılda da alışveriş yapan ortak müşterileri eşleştirir."""
    s_before = df[df["Order Year"] == year_before].groupby("Customer ID")["Sales"].agg(agg)
    s_after = df[df["Order Year"] == year_after].groupby("Customer ID")["Sales"].agg(agg)
    paired = pd.concat(
        [s_before.rename(f"Y{year_before}"), s_after.rename(f"Y{year_after}")],
        axis=1,
    ).dropna()
    return paired


def one_row_per_order(df: pd.DataFrame) -> pd.DataFrame:
    """Her siparişten (Order ID) dosyadaki ilk satırı alır; sipariş düzeyindeki değişkenler için gözlem birimidir."""
    return df.drop_duplicates("Order ID")


def paired_coverage(df: pd.DataFrame, year_before: int = 2017, year_after: int = 2018) -> Dict[str, int]:
    """T4 eşleştirmesine giren ve dışarıda kalan müşteri sayılarını döndürür."""
    before = set(df.loc[df["Order Year"] == year_before, "Customer ID"])
    after = set(df.loc[df["Order Year"] == year_after, "Customer ID"])
    return {
        "before": len(before),
        "after": len(after),
        "both": len(before & after),
        "either": len(before | after),
        "excluded": len(before ^ after),
    }


def _add_unit_note(res: Dict[str, Any], note: str) -> None:
    """Varsayım adımının (5. adım) başına gözlem birimini ekler."""
    step = res["steps"][4]
    step["content"] = f"Gözlem birimi: {note}\n{step['content']}"


# Hataların test bağlamındaki anlamı: (I. Tip Hata, II. Tip Hata)
ERROR_MEANINGS = {
    "one_sample_t": (
        "Ortalama satır tutarı gerçekte 220 dolarken farklı olduğu sonucuna varmak",
        "Ortalama gerçekte 220 dolardan farklıyken bunu gösterememek",
    ),
    "one_prop_z": (
        "Yüksek tutarlı satır oranı gerçekte %25 iken farklı olduğu sonucuna varmak",
        "Oran gerçekte %25'ten farklıyken bunu gösterememek",
    ),
    "two_sample_t": (
        "Teknoloji ortalaması gerçekte daha yüksek değilken yüksek olduğu sonucuna varmak",
        "Teknoloji ortalaması gerçekte daha yüksekken bunu gösterememek",
    ),
    "paired_t": (
        "Müşteri harcaması gerçekte artmamışken arttığı sonucuna varmak",
        "Harcama gerçekte artmışken bunu gösterememek",
    ),
    "two_prop_z": (
        "Kurumsal hızlı kargolama oranı gerçekte daha düşük değilken düşük olduğu sonucuna varmak",
        "Kurumsal oran gerçekte daha düşükken bunu gösterememek",
    ),
}


def run_all_default_tests(
    df: pd.DataFrame,
    alpha: float = 0.05,
) -> Dict[str, Dict[str, Any]]:
    """5 zorunlu hipotez testini (hem tek yönlü hem çift yönlü) varsayılan senaryolarla çalıştırır."""
    # 1) Tek Örneklem Ortalama t-Testi (Çift Yönlü)
    res_1t = one_sample_t_test(
        sample=df["Sales"],
        mu0=220.0,
        alternative="two-sided",
        alpha=alpha,
        variable_name="Sales ($)",
        research_question="Sipariş satırlarının ortalama satış tutarı (Sales) 220 dolardan anlamlı düzeyde farklı mıdır?",
    )

    # 2) Tek Örneklem Oran z-Testi (Çift Yönlü)
    high_sales_count = int((df["Sales"] >= 200.0).sum())
    res_1p = one_proportion_z_test(
        successes=high_sales_count,
        n=len(df),
        p0=0.25,
        alternative="two-sided",
        alpha=alpha,
        event_label="Yüksek Tutarlı Satır (Sales ≥ 200$)",
        research_question="200 dolar ve üzeri yüksek tutarlı satırların tüm sipariş satırları içindeki oranı %25'ten anlamlı düzeyde farklı mıdır?",
    )

    # 3) Bağımsız İki Örneklem Ortalama t-Testi (Tek Yönlü - Sağ Kuyruk)
    tech_sales = df.loc[df["Category"] == "Technology", "Sales"]
    furn_sales = df.loc[df["Category"] == "Furniture", "Sales"]
    res_2t = two_sample_t_test(
        sample1=tech_sales,
        sample2=furn_sales,
        group1_name="Technology",
        group2_name="Furniture",
        alternative="greater",
        alpha=alpha,
        variable_name="Sales ($)",
        research_question="Teknoloji (Technology) kategorisindeki sipariş satırlarının ortalama tutarı, Mobilya (Furniture) kategorisindekinden anlamlı düzeyde daha yüksek midir?",
    )

    # 4) Bağımlı İki Örneklem Ortalama t-Testi (Tek Yönlü - Sağ Kuyruk)
    paired_df = prepare_paired_customer_sales(df, year_before=2017, year_after=2018, agg="sum")
    res_paired = paired_t_test(
        after_values=paired_df["Y2018"],
        before_values=paired_df["Y2017"],
        after_label="2018 Yıllık Müşteri Harcaması ($)",
        before_label="2017 Yıllık Müşteri Harcaması ($)",
        alternative="greater",
        alpha=alpha,
        research_question="Hem 2017 hem 2018 yıllarında alışveriş yapan aynı müşterilerin yıllık toplam harcamaları 2018 yılında 2017 yılına göre anlamlı düzeyde artmış mıdır?",
    )

    # 5) İki Örneklem Oran z-Testi (Tek Yönlü - Sol Kuyruk)
    # Ship Days aynı siparişin bütün satırlarında aynıdır; bu yüzden gözlem birimi satır değil sipariştir
    orders = one_row_per_order(df)
    corp_df = orders[orders["Segment"] == "Corporate"]
    cons_df = orders[orders["Segment"] == "Consumer"]
    res_2p = two_proportion_z_test(
        x1=int((corp_df["Ship Days"] <= 2).sum()),
        n1=len(corp_df),
        x2=int((cons_df["Ship Days"] <= 2).sum()),
        n2=len(cons_df),
        group1_name="Corporate",
        group2_name="Consumer",
        event_label="Hızlı Kargolama (Ship Days ≤ 2 gün)",
        alternative="less",
        alpha=alpha,
        research_question="Kurumsal (Corporate) segmentte 2 gün içinde kargoya verilen siparişlerin oranı, Bireysel (Consumer) segmentindeki orandan anlamlı düzeyde daha düşük müdür?",
    )

    for res in (res_1t, res_1p, res_2t):
        _add_unit_note(res, "sipariş satırı. Aynı siparişin satırları ilişkili olabilir; gözlem birimi kontrolü ayrıca yapılmıştır.")
    _add_unit_note(res_paired, "iki yılda da alışveriş yapan müşteri.")
    _add_unit_note(res_2p, "sipariş. Her Order ID bir kez sayılmıştır.")

    return {
        "one_sample_t": res_1t,
        "one_prop_z": res_1p,
        "two_sample_t": res_2t,
        "paired_t": res_paired,
        "two_prop_z": res_2p,
    }


def build_combined_alpha_summary(
    results: Dict[str, Dict[str, Any]],
) -> pd.DataFrame:
    """Tüm 5 test için α ∈ {0.01, 0.05, 0.10} karar özetini tek karşılaştırma tablosunda birleştirir."""
    rows: List[Dict[str, Any]] = []
    for res in results.values():
        atable = res["alpha_table"]
        decisions = {
            f"α = {row['Alpha (α)']:.2f}": row["p-değeri Kararı"]
            for _, row in atable.iterrows()
        }
        unique_decisions = set(decisions.values())
        rows.append(
            {
                "Test Adı": res["test_name"],
                "Yön": ALT_LABELS_TR[res["alternative"]],
                "Dağılım": res["distribution"].upper(),
                "Test İstatistiği": round(res["statistic"], 4),
                "df": "-" if res["df"] is None else format_df(res["df"]),
                "p-değeri": round(res["p_value"], 6),
                **decisions,
                "α Duyarlılığı": "Karar Değişiyor" if len(unique_decisions) > 1 else "Karar Sabit",
            }
        )
    return pd.DataFrame(rows)


def build_unit_check(df: pd.DataFrame, results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Testleri farklı gözlem birimiyle tekrarlar ve ana analizle yan yana gösterir."""
    orders = one_row_per_order(df)
    by_cat = {cat: orders.loc[orders["Category"] == cat, "Sales"] for cat in ("Technology", "Furniture")}
    seg = {name: df.loc[df["Segment"] == name, "Ship Days"] <= 2 for name in ("Corporate", "Consumer")}
    totals = (
        df[df["Order Year"].isin([2017, 2018])]
        .pivot_table(index="Customer ID", columns="Order Year", values="Sales", aggfunc="sum")
        .fillna(0.0)
    )
    checks = {
        "one_sample_t": one_sample_t_test(orders["Sales"], mu0=220.0, alternative="two-sided"),
        "one_prop_z": one_proportion_z_test(
            successes=int((orders["Sales"] >= 200.0).sum()), n=len(orders), p0=0.25, alternative="two-sided"
        ),
        "two_sample_t": two_sample_t_test(by_cat["Technology"], by_cat["Furniture"], alternative="greater"),
        "paired_t": paired_t_test(totals[2018], totals[2017], alternative="greater"),
        "two_prop_z": two_proportion_z_test(
            x1=int(seg["Corporate"].sum()),
            n1=len(seg["Corporate"]),
            x2=int(seg["Consumer"].sum()),
            n2=len(seg["Consumer"]),
            alternative="less",
        ),
    }
    units = {
        "one_sample_t": ("Sipariş satırı", "Sipariş başına ilk satır"),
        "one_prop_z": ("Sipariş satırı", "Sipariş başına ilk satır"),
        "two_sample_t": ("Sipariş satırı", "Sipariş başına ilk satır"),
        "paired_t": ("İki yılda da alışveriş yapan müşteri", "Tüm müşteriler (alışverişsiz yıl = 0)"),
        "two_prop_z": ("Sipariş", "Sipariş satırı"),
    }

    def size(res: Dict[str, Any]) -> str:
        s = res["sample_summary"]
        if "n1" in s:
            return f"{s['n1']:,} + {s['n2']:,}"
        return f"{s.get('n', s.get('n_pairs')):,}"

    rows: List[Dict[str, Any]] = []
    for no, key in enumerate(units, start=1):
        for role, unit, res in zip(("Ana analiz", "Kontrol"), units[key], (results[key], checks[key])):
            decisions = {f"α = {r['Alpha (α)']:.2f}": r["p-değeri Kararı"] for _, r in res["alpha_table"].iterrows()}
            rows.append(
                {
                    "Test": f"T{no}",
                    "Rol": role,
                    "Gözlem Birimi": unit,
                    "n": size(res),
                    "Test İstatistiği": round(res["statistic"], 4),
                    "p-değeri": round(res["p_value"], 6),
                    **decisions,
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from src.preprocess import preprocess_data

    df_clean, _ = preprocess_data()
    all_res = run_all_default_tests(df_clean, alpha=0.05)
    print("=== 5 TEST ALPHA KARŞILAŞTIRMA ÖZETİ ===")
    print(build_combined_alpha_summary(all_res).to_string(index=False))
