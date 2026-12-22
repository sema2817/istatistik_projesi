"""5 zorunlu hipotez testinin ders formülleriyle manuel hesaplanması,
11 adımlık yapılandırılmış çıktı ve alpha in [0.01, 0.05, 0.10] karar tablosu modülü.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import levene, norm, shapiro, t as t_dist

ALPHA_LEVELS: Tuple[float, ...] = (0.01, 0.05, 0.10)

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


def _manual_skew(arr: np.ndarray) -> float:
    n = len(arr)
    if n < 3:
        return 0.0
    m = _manual_mean(arr)
    s = _manual_std(arr)
    if s == 0:
        return 0.0
    return float((n / ((n - 1) * (n - 2))) * np.sum(((arr - m) / s) ** 3))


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


def _shapiro_note(arr: np.ndarray, label: str) -> str:
    """Normallik kontrolü (n<=5000 için Shapiro-Wilk, büyük n için örneklem + CLT yorumu)."""
    n = len(arr)
    skew_val = _manual_skew(arr)
    if n <= 5000:
        w_stat, w_p = shapiro(arr)
        shapiro_txt = f"Shapiro-Wilk W = {w_stat:.4f}, p = {w_p:.4g}"
    else:
        rng = np.random.default_rng(42)
        sub = rng.choice(arr, size=5000, replace=False)
        w_stat, w_p = shapiro(sub)
        shapiro_txt = f"Shapiro-Wilk (5000 alt-örneklem) W = {w_stat:.4f}, p = {w_p:.4g}"
    clt_txt = (
        f"Örneklem büyüklüğü (n = {n:,} ≥ 30) yeterince büyük olduğundan Merkezi Limit Teoremi (CLT) "
        f"gereğince örneklem ortalamasının dağılımı yaklaşık normal kabul edilebilir."
        if n >= 30
        else f"Örneklem büyüklüğü küçük (n = {n}) olduğundan normallik varsayımı dikkatle incelenmelidir."
    )
    return f"{label}: çarpıklık = {skew_val:.3f}, {shapiro_txt}. {clt_txt}"


def _build_11_steps(
    research_question: str,
    h0_text: str,
    h1_text: str,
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
    df_txt = f", serbestlik derecesi (df) = {df:.2f}" if df is not None else ""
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
            "title": "Sıfır (H₀) ve Alternatif (H₁) Hipotezlerin Belirlenmesi",
            "content": f"H₀: {h0_text}\nH₁: {h1_text}",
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
            "title": "Test İstatistiğinin Hesaplanması (Manuel Ders Formülü)",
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
    """Tek örneklem ortalama t-testini ders formülüyle hesaplar."""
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
    h0_text = f"μ = {mu0:g} ({variable_name} kitle ortalaması {mu0:g} değerine eşittir)"
    h1_text = f"μ {alt_symbol} {mu0:g}"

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
        f"1) Nicel ve sürekli ölçüm düzeyi: {variable_name} nicel bir değişkendir.\n"
        f"2) Gözlemlerin bağımsızlığı: Sipariş satırları farklı işlem kayıtları olarak değerlendirilmiştir (n = {n:,}).\n"
        f"3) Normallik / CLT: {_shapiro_note(arr, variable_name)}"
    )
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
        h1_text=h1_text,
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
        "h1": h1_text,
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
    event_label: str = "Yüksek Tutarlı Sipariş (Sales ≥ 200$)",
    research_question: Optional[str] = None,
) -> Dict[str, Any]:
    """Tek örneklem oran z-testini ders formülüyle (SE₀ = sqrt(p₀(1-p₀)/n)) hesaplar."""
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
    h0_text = f"p = {p0:.4g} ({event_label} kitle oranı %{p0*100:.1f} değerine eşittir)"
    h1_text = f"p {alt_symbol} {p0:.4g}"

    rq = research_question or (
        f"Veri setindeki '{event_label}' oranı %{p0*100:.1f} değerinden "
        f"{'farklı mıdır' if alternative == 'two-sided' else ('daha büyük müdür' if alternative == 'greater' else 'daha küçük müdür')}?"
    )
    reason = (
        "İkili (başarı/başarısızlık) bir kategorik olayın kitle oranının (p) belirli bir referans oran (p₀) "
        "ile karşılaştırılması amaçlandığından ve normal yaklaşım koşulları sağlandığından Tek Örneklem Oran z-Testi seçilmiştir."
    )
    assumptions = (
        f"1) İkili (Bernoulli) sonuç yapısı: Her sipariş '{event_label}' koşulunu sağlar veya sağlamaz.\n"
        f"2) Normal yaklaşım koşulu (n·p₀ ≥ 10 ve n·(1-p₀) ≥ 10): "
        f"n·p₀ = {np0:.1f} ≥ 10 ve n·(1-p₀) = {nq0:.1f} ≥ 10 → "
        f"{'SAĞLANIYOR' if (np0 >= 10 and nq0 >= 10) else 'SAĞLANMIYOR'}.\n"
        f"3) Örneklem büyüklüğü: n = {n:,}, gözlenen başarı = {successes:,} (p̂ = {p_hat:.4f})."
    )
    formula_calc = (
        f"Formül: z = (p̂ - p₀) / √[p₀(1 - p₀) / n]\n"
        f"x = {successes:,}, n = {n:,}, p̂ = {p_hat:.6f}, p₀ = {p0:.4g}, SE₀ = {se0:.6f}\n"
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
        h1_text=h1_text,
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
        "h1": h1_text,
        "research_question": rq,
        "formula_latex": r"z = \frac{\hat{p} - p_0}{\sqrt{\frac{p_0(1 - p_0)}{n}}}",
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
    equal_var: bool = False,
    alpha: float = 0.05,
    variable_name: str = "Sales",
    research_question: Optional[str] = None,
) -> Dict[str, Any]:
    """Bağımsız iki örneklem ortalama t-testini (Welch veya Student) ders formülüyle hesaplar."""
    arr1 = np.asarray(pd.Series(sample1).dropna(), dtype=float)
    arr2 = np.asarray(pd.Series(sample2).dropna(), dtype=float)
    n1, n2 = len(arr1), len(arr2)
    if n1 < 2 or n2 < 2:
        raise ValueError("Her iki grupta en az 2 gözlem bulunmalıdır.")

    m1, m2 = _manual_mean(arr1), _manual_mean(arr2)
    v1, v2 = _manual_var(arr1), _manual_var(arr2)
    s1, s2 = math.sqrt(v1), math.sqrt(v2)
    lev_stat, lev_p = levene(arr1, arr2)

    if equal_var:
        df = float(n1 + n2 - 2)
        sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / df
        se = math.sqrt(sp2 * (1.0 / n1 + 1.0 / n2))
        variant_label = "Student (Eşit Varyanslı / Havuzlanmış)"
        formula_latex = (
            r"t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{s_p^2\left(\frac{1}{n_1} + \frac{1}{n_2}\right)}}, "
            r"\quad s_p^2 = \frac{(n_1-1)s_1^2 + (n_2-1)s_2^2}{n_1+n_2-2}"
        )
        formula_calc = (
            f"Formül (Student Havuzlanmış): t = (x̄₁ - x̄₂) / √[s_p²(1/n₁ + 1/n₂)]\n"
            f"Grup 1 ({group1_name}): n₁ = {n1:,}, x̄₁ = {m1:.4f}, s₁ = {s1:.4f}\n"
            f"Grup 2 ({group2_name}): n₂ = {n2:,}, x̄₂ = {m2:.4f}, s₂ = {s2:.4f}\n"
            f"s_p² = {sp2:.4f}, SE = {se:.6f}, df = {df:.0f}\n"
            f"t = ({m1:.4f} - {m2:.4f}) / {se:.6f} = {(m1 - m2) / se:.6f}"
        )
    else:
        se2 = v1 / n1 + v2 / n2
        se = math.sqrt(se2)
        df = (se2 ** 2) / (((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1))
        variant_label = "Welch (Eşit Olmayan Varyanslı)"
        formula_latex = (
            r"t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}}}, "
            r"\quad df = \frac{\left(\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}\right)^2}"
            r"{\frac{(s_1^2/n_1)^2}{n_1-1} + \frac{(s_2^2/n_2)^2}{n_2-1}}"
        )
        formula_calc = (
            f"Formül (Welch): t = (x̄₁ - x̄₂) / √(s₁²/n₁ + s₂²/n₂)\n"
            f"Grup 1 ({group1_name}): n₁ = {n1:,}, x̄₁ = {m1:.4f}, s₁ = {s1:.4f}\n"
            f"Grup 2 ({group2_name}): n₂ = {n2:,}, x̄₂ = {m2:.4f}, s₂ = {s2:.4f}\n"
            f"SE = {se:.6f}, Welch-Satterthwaite df = {df:.2f}\n"
            f"t = ({m1:.4f} - {m2:.4f}) / {se:.6f} = {(m1 - m2) / se:.6f}"
        )

    t_stat = (m1 - m2) / se
    p_value = _compute_p_value(t_stat, "t", alternative, df)
    alpha_table = build_alpha_decision_table(t_stat, p_value, "t", alternative, df)

    alt_symbol = {"two-sided": "≠", "greater": ">", "less": "<"}[alternative]
    h0_text = f"μ₁ = μ₂ ({group1_name} ve {group2_name} gruplarının ortalama {variable_name} değerleri eşittir)"
    h1_text = f"μ₁ {alt_symbol} μ₂"

    rq = research_question or (
        f"{group1_name} grubunun ortalama {variable_name} değeri, {group2_name} grubundan "
        f"{'farklı mıdır' if alternative == 'two-sided' else ('daha yüksek midir' if alternative == 'greater' else 'daha düşük müdür')}?"
    )
    reason = (
        f"Birbirinden bağımsız iki farklı grubun ({group1_name} ve {group2_name}) nicel {variable_name} ortalamaları "
        f"karşılaştırılmaktadır. Levene varyans homojenliği testi sonucu (F = {lev_stat:.4f}, p = {lev_p:.5f}) "
        f"{'varyansların eşit olmadığını (p < 0.05)' if lev_p < 0.05 else 'varyans homojenliğinin reddedilemediğini (p ≥ 0.05)'} "
        f"göstermektedir; test {variant_label} yaklaşımı ile uygulanmıştır."
    )
    assumptions = (
        f"1) Bağımsızlık: {group1_name} (n₁ = {n1:,}) ve {group2_name} (n₂ = {n2:,}) ayrı kategori gözlemleridir.\n"
        f"2) Varyans Homojenliği (Levene Testi): F = {lev_stat:.4f}, p = {lev_p:.6f} "
        f"({'Varyanslar heterojen → Welch uygun' if lev_p < 0.05 else 'Varyanslar homojen kabul edilebilir'}).\n"
        f"3) Normallik / CLT:\n"
        f"   • {_shapiro_note(arr1, group1_name)}\n"
        f"   • {_shapiro_note(arr2, group2_name)}"
    )

    interp_reject = (
        f"α = {alpha:.2f} anlamlılık düzeyinde H₀ reddedilmiştir (t = {t_stat:.4f}, df = {df:.2f}, p = {p_value:.6f}). "
        f"{group1_name} grubunun ortalaması ({m1:.2f}) ile {group2_name} grubunun ortalaması ({m2:.2f}) arasındaki "
        f"{m1 - m2:+.2f} birimlik fark istatistiksel olarak anlamlıdır."
    )
    interp_fail = (
        f"α = {alpha:.2f} anlamlılık düzeyinde H₀ reddedilememiştir (t = {t_stat:.4f}, df = {df:.2f}, p = {p_value:.6f}). "
        f"{group1_name} ({m1:.2f}) ve {group2_name} ({m2:.2f}) grupları arasında istatistiksel olarak anlamlı fark bulunamamıştır."
    )

    steps = _build_11_steps(
        research_question=rq,
        h0_text=h0_text,
        h1_text=h1_text,
        alternative=alternative,
        test_name=f"Bağımsız İki Örneklem Ortalama t-Testi ({variant_label})",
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
        "test_name": f"Bağımsız İki Örneklem t-Testi ({'Student' if equal_var else 'Welch'})",
        "test_name_en": "Independent Two-Sample T-Test",
        "distribution": "t",
        "alternative": alternative,
        "alpha": alpha,
        "statistic": t_stat,
        "df": df,
        "p_value": p_value,
        "h0": h0_text,
        "h1": h1_text,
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
            "equal_var": equal_var,
            "levene_stat": float(lev_stat),
            "levene_p": float(lev_p),
        },
        "alpha_table": alpha_table,
        "steps": steps,
        "raw_inputs": {
            "sample1": arr1,
            "sample2": arr2,
            "equal_var": equal_var,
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
    """Bağımlı (eşleştirilmiş) iki örneklem ortalama t-testini ders formülüyle hesaplar."""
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
    h0_text = f"μ_d = 0 ({after_label} ile {before_label} arasındaki ortalama fark sıfırdır)"
    h1_text = f"μ_d {alt_symbol} 0 (d = {after_label} - {before_label})"

    rq = research_question or (
        f"Aynı müşteriler için {after_label} ile {before_label} değerleri karşılaştırıldığında ortalama fark "
        f"{'sıfırdan farklı mıdır' if alternative == 'two-sided' else ('pozitif yönde artmış mıdır' if alternative == 'greater' else 'negatif yönde azalmış mıdır')}?"
    )
    reason = (
        f"Aynı gözlem birimlerinin (ortak Customer ID, n = {n:,} müşteri) iki farklı dönemdeki ölçümleri "
        "karşılaştırıldığı için gözlemler eşleştirilmiştir (bağımlı). Bu nedenle fark serisi (dᵢ = x₁ᵢ - x₂ᵢ) "
        "üzerinden Bağımlı İki Örneklem Ortalama t-Testi uygulanmıştır."
    )
    assumptions = (
        f"1) Eşleştirilmiş gözlemler: Her satır aynı müşterinin iki dönemdeki ölçümünü temsil eder (n = {n:,} çift).\n"
        f"2) Fark değişkeni (d = {after_label} - {before_label}) nicel ve süreklidir.\n"
        f"3) Farkların Normalliği / CLT: {_shapiro_note(diffs, 'Fark Serisi (d)')}"
    )
    formula_calc = (
        f"Formül: t = d̄ / (s_d / √n),  dᵢ = x_sonra,i - x_önce,i\n"
        f"n = {n:,}, x̄_sonra = {m_after:.4f}, x̄_önce = {m_before:.4f}\n"
        f"d̄ = {d_bar:.4f}, s_d = {sd:.4f}, SE_d = {se_d:.6f}, df = {df:.0f}\n"
        f"t = {d_bar:.4f} / ({sd:.4f} / √{n}) = {t_stat:.6f}"
    )

    interp_reject = (
        f"α = {alpha:.2f} anlamlılık düzeyinde H₀ reddedilmiştir (t = {t_stat:.4f}, df = {int(df)}, p = {p_value:.6f}). "
        f"Aynı müşteriler için {after_label} ortalaması ({m_after:.2f}) ile {before_label} ortalaması ({m_before:.2f}) "
        f"arasındaki d̄ = {d_bar:+.2f} farkı istatistiksel olarak anlamlıdır."
    )
    interp_fail = (
        f"α = {alpha:.2f} anlamlılık düzeyinde H₀ reddedilememiştir (t = {t_stat:.4f}, df = {int(df)}, p = {p_value:.6f}). "
        f"Ortalama fark d̄ = {d_bar:+.2f} gözlemlenmiş olsa da bu değişim α = {alpha:.2f} düzeyinde istatistiksel "
        "olarak anlamlı bulunmamıştır."
    )

    steps = _build_11_steps(
        research_question=rq,
        h0_text=h0_text,
        h1_text=h1_text,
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
        "h1": h1_text,
        "research_question": rq,
        "formula_latex": r"t = \frac{\bar{d}}{s_d / \sqrt{n}}, \quad d_i = x_{1i} - x_{2i}, \quad df = n - 1",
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
    event_label: str = "Hızlı Teslimat (Ship Days ≤ 2 gün)",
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

    c1_s, c1_f = n1 * p_pool, n1 * (1.0 - p_pool)
    c2_s, c2_f = n2 * p_pool, n2 * (1.0 - p_pool)
    cond_ok = min(c1_s, c1_f, c2_s, c2_f) >= 10

    alt_symbol = {"two-sided": "≠", "greater": ">", "less": "<"}[alternative]
    h0_text = f"p₁ = p₂ ({group1_name} ve {group2_name} gruplarında '{event_label}' oranları eşittir)"
    h1_text = f"p₁ {alt_symbol} p₂"

    rq = research_question or (
        f"{group1_name} grubundaki '{event_label}' oranı, {group2_name} grubundaki orandan "
        f"{'farklı mıdır' if alternative == 'two-sided' else ('daha yüksek midir' if alternative == 'greater' else 'daha düşük müdür')}?"
    )
    reason = (
        f"Bağımsız iki grupta ({group1_name} ve {group2_name}) ikili bir kategorik olayın ('{event_label}') "
        "gerçekleşme oranları karşılaştırıldığından ve havuzlanmış normal yaklaşım koşulları sağlandığından "
        "İki Örneklem Oran z-Testi seçilmiştir."
    )
    assumptions = (
        f"1) Bağımsız iki örneklem: {group1_name} (n₁ = {n1:,}) ve {group2_name} (n₂ = {n2:,}) ayrı segmentlerdir.\n"
        f"2) Havuzlanmış oran (p̂ = {p_pool:.4f}) altında beklenen başarı/başarısızlık sayıları ≥ 10:\n"
        f"   • n₁·p̂ = {c1_s:.1f}, n₁·(1-p̂) = {c1_f:.1f}\n"
        f"   • n₂·p̂ = {c2_s:.1f}, n₂·(1-p̂) = {c2_f:.1f} → {'SAĞLANIYOR' if cond_ok else 'SAĞLANMIYOR'}."
    )
    formula_calc = (
        f"Formül: z = (p̂₁ - p̂₂) / √[p̂(1 - p̂)(1/n₁ + 1/n₂)],  p̂ = (x₁ + x₂) / (n₁ + n₂)\n"
        f"Grup 1 ({group1_name}): x₁ = {x1:,}, n₁ = {n1:,}, p̂₁ = {p1:.6f}\n"
        f"Grup 2 ({group2_name}): x₂ = {x2:,}, n₂ = {n2:,}, p̂₂ = {p2:.6f}\n"
        f"Havuzlanmış p̂ = {p_pool:.6f}, SE = {se:.6f}\n"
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
        h1_text=h1_text,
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
        "h1": h1_text,
        "research_question": rq,
        "formula_latex": (
            r"z = \frac{\hat{p}_1 - \hat{p}_2}{\sqrt{\hat{p}(1-\hat{p})\left(\frac{1}{n_1}+\frac{1}{n_2}\right)}}, "
            r"\quad \hat{p} = \frac{x_1 + x_2}{n_1 + n_2}"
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
        research_question="Mağaza siparişlerinin ortalama satış tutarı (Sales) 220 dolardan anlamlı düzeyde farklı mıdır?",
    )

    # 2) Tek Örneklem Oran z-Testi (Çift Yönlü)
    high_sales_count = int((df["Sales"] >= 200.0).sum())
    res_1p = one_proportion_z_test(
        successes=high_sales_count,
        n=len(df),
        p0=0.25,
        alternative="two-sided",
        alpha=alpha,
        event_label="Yüksek Tutarlı Sipariş (Sales ≥ 200$)",
        research_question="200 dolar ve üzeri yüksek tutarlı siparişlerin toplam siparişler içindeki oranı %25'ten anlamlı düzeyde farklı mıdır?",
    )

    # 3) Bağımsız İki Örneklem Ortalama t-Testi - Welch (Tek Yönlü - Sağ Kuyruk)
    tech_sales = df.loc[df["Category"] == "Technology", "Sales"]
    furn_sales = df.loc[df["Category"] == "Furniture", "Sales"]
    res_2t = two_sample_t_test(
        sample1=tech_sales,
        sample2=furn_sales,
        group1_name="Technology",
        group2_name="Furniture",
        alternative="greater",
        equal_var=False,
        alpha=alpha,
        variable_name="Sales ($)",
        research_question="Teknoloji (Technology) kategorisindeki siparişlerin ortalama satış tutarı, Mobilya (Furniture) kategorisinden anlamlı düzeyde daha yüksek midir?",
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
    corp_df = df[df["Segment"] == "Corporate"]
    cons_df = df[df["Segment"] == "Consumer"]
    res_2p = two_proportion_z_test(
        x1=int((corp_df["Ship Days"] <= 2).sum()),
        n1=len(corp_df),
        x2=int((cons_df["Ship Days"] <= 2).sum()),
        n2=len(cons_df),
        group1_name="Corporate",
        group2_name="Consumer",
        event_label="Hızlı Teslimat (Ship Days ≤ 2 gün)",
        alternative="less",
        alpha=alpha,
        research_question="Kurumsal (Corporate) segmentteki hızlı teslimat (≤ 2 gün) oranı, Bireysel (Consumer) segmentindeki orandan anlamlı düzeyde daha düşük müdür?",
    )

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
                "df": "-" if res["df"] is None else f"{res['df']:.2f}",
                "p-değeri": round(res["p_value"], 6),
                **decisions,
                "α Duyarlılığı": "Karar Değişiyor" if len(unique_decisions) > 1 else "Karar Sabit",
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from src.preprocess import preprocess_data

    df_clean, _ = preprocess_data()
    all_res = run_all_default_tests(df_clean, alpha=0.05)
    print("=== 5 TEST ALPHA KARŞILAŞTIRMA ÖZETİ ===")
    print(build_combined_alpha_summary(all_res).to_string(index=False))
