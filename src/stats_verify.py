"""Manuel hipotez testi sonuçlarını scipy ve statsmodels ile doğrulayan modül."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

from src.stats_manual import ALT_LABELS_TR

_SM_ALT_MAP = {
    "two-sided": "two-sided",
    "greater": "larger",
    "less": "smaller",
}


def verify_single_test(manual_result: Dict[str, Any], tol: float = 1e-9) -> Dict[str, Any]:
    """Tek bir manuel test sonucunu ilgili scipy / statsmodels fonksiyonuyla doğrular."""
    key = manual_result["test_key"]
    inp = manual_result["raw_inputs"]
    alt = inp["alternative"]

    if key == "one_sample_t":
        lib_res = stats.ttest_1samp(inp["sample"], popmean=inp["mu0"], alternative=alt)
        lib_stat = float(lib_res.statistic)
        lib_p = float(lib_res.pvalue)
        lib_fn = f"scipy.stats.ttest_1samp(alternative='{alt}')"
    elif key == "one_prop_z":
        sm_alt = _SM_ALT_MAP[alt]
        lib_stat_raw, lib_p_raw = proportions_ztest(
            count=inp["successes"],
            nobs=inp["n"],
            value=inp["p0"],
            alternative=sm_alt,
            prop_var=inp["p0"],
        )
        lib_stat = float(lib_stat_raw)
        lib_p = float(lib_p_raw)
        lib_fn = f"statsmodels.proportions_ztest(alternative='{sm_alt}', prop_var=p0)"
    elif key == "two_sample_t":
        lib_res = stats.ttest_ind(
            inp["sample1"],
            inp["sample2"],
            equal_var=inp["equal_var"],
            alternative=alt,
        )
        lib_stat = float(lib_res.statistic)
        lib_p = float(lib_res.pvalue)
        lib_fn = (
            f"scipy.stats.ttest_ind(equal_var={inp['equal_var']}, alternative='{alt}')"
        )
    elif key == "paired_t":
        lib_res = stats.ttest_rel(inp["sample1"], inp["sample2"], alternative=alt)
        lib_stat = float(lib_res.statistic)
        lib_p = float(lib_res.pvalue)
        lib_fn = f"scipy.stats.ttest_rel(alternative='{alt}')"
    elif key == "two_prop_z":
        sm_alt = _SM_ALT_MAP[alt]
        lib_stat_raw, lib_p_raw = proportions_ztest(
            count=[inp["x1"], inp["x2"]],
            nobs=[inp["n1"], inp["n2"]],
            alternative=sm_alt,
        )
        lib_stat = float(lib_stat_raw)
        lib_p = float(lib_p_raw)
        lib_fn = f"statsmodels.proportions_ztest(alternative='{sm_alt}')"
    else:
        raise ValueError(f"Bilinmeyen test anahtarı: {key}")

    man_stat = float(manual_result["statistic"])
    man_p = float(manual_result["p_value"])
    diff_stat = abs(man_stat - lib_stat)
    diff_p = abs(man_p - lib_p)
    matched = diff_stat <= tol and diff_p <= tol

    return {
        "Test Anahtarı": key,
        "Test Adı": manual_result["test_name"],
        "Yön": ALT_LABELS_TR[alt],
        "Manuel İstatistik": man_stat,
        "Kütüphane İstatistik": lib_stat,
        "İstatistik Farkı |Δ|": diff_stat,
        "Manuel p-değeri": man_p,
        "Kütüphane p-değeri": lib_p,
        "p-değeri Farkı |Δ|": diff_p,
        "Doğrulama": "Eşleşiyor" if matched else "Fark Var",
        "Kütüphane Fonksiyonu": lib_fn,
    }


def verify_all_tests(
    manual_results: Dict[str, Dict[str, Any]],
    tol: float = 1e-9,
) -> pd.DataFrame:
    """Tüm manuel hipotez testi sonuçlarını doğrular ve karşılaştırma tablosu döndürür."""
    rows: List[Dict[str, Any]] = [
        verify_single_test(res, tol=tol) for res in manual_results.values()
    ]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from src.preprocess import preprocess_data
    from src.stats_manual import run_all_default_tests

    df_clean, _ = preprocess_data()
    man_results = run_all_default_tests(df_clean)
    ver_df = verify_all_tests(man_results)
    print("=== MANUEL VS KÜTÜPHANE DOĞRULAMA TABLOSU ===")
    print(ver_df.drop(columns=["Test Anahtarı"]).to_string(index=False))
