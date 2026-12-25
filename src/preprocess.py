"""Veri yükleme, ön işleme, aykırı değer analizi ve betimsel istatistikler modülü."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_DATA_PATH = PROJECT_ROOT / "data" / "train.csv"
ROOT_CSV_PATH = PROJECT_ROOT / "train.csv"

QUANTITATIVE_COLS = ["Sales", "Ship Days", "Order Year", "Order Month"]
CATEGORICAL_COLS = ["Category", "Sub-Category", "Segment", "Region", "Ship Mode"]

# Analizde kullanılan değişkenler: (ad, tür, açıklama, kullanıldığı yer)
VARIABLE_TYPES = [
    ("Sales", "Nicel, sürekli", "Sipariş satırının satış tutarı ($)", "T1, T2, T3, T4"),
    ("Ship Days", "Nicel, kesikli", "Ship Date − Order Date: kargoya veriliş süresi (gün)", "T5"),
    ("Order Year", "Nicel, kesikli", "Sipariş yılı (2015–2018)", "T4 (eşleştirme)"),
    ("Order Month", "Nicel, kesikli", "Sipariş ayı (1–12)", "Betimsel analiz"),
    ("Category", "Kategorik, nominal", "Ürün kategorisi (3 sınıf)", "T3"),
    ("Segment", "Kategorik, nominal", "Müşteri segmenti (3 sınıf)", "T5"),
    ("Region", "Kategorik, nominal", "Satış bölgesi (4 sınıf)", "Betimsel analiz"),
    ("Sub-Category", "Kategorik, nominal", "Ürün alt kategorisi (17 sınıf)", "Betimsel analiz"),
    ("Ship Mode", "Kategorik, sıralı", "Kargo hız sınıfı (4 sınıf)", "Betimsel analiz"),
    ("Order Date, Ship Date", "Tarih", "Sipariş ve kargoya veriliş tarihleri", "Ship Days, Order Year"),
    ("Order ID, Customer ID", "Tanımlayıcı", "Sipariş ve müşteri kimlikleri", "T4, T5 (gözlem birimi)"),
]


def resolve_data_path(filepath: Optional[str | Path] = None) -> Path:
    """Veri dosyasının konumunu sırasıyla kontrol ederek döndürür."""
    candidates: List[Path] = []
    if filepath is not None and str(filepath).strip():
        candidates.append(Path(filepath))
    candidates.extend([PROJECT_DATA_PATH, ROOT_CSV_PATH])

    for path in candidates:
        if path.exists() and path.is_file():
            return path

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Veri dosyası bulunamadı. Kontrol edilen yollar: {searched}")


def load_raw_data(filepath: Optional[str | Path] = None) -> Tuple[pd.DataFrame, Path]:
    """Ham CSV verisini dayfirst=True ve Sales sayısal dönüşümü ile okur."""
    path = resolve_data_path(filepath)
    try:
        df = pd.read_csv(
            path,
            parse_dates=["Order Date", "Ship Date"],
            dayfirst=True,
        )
    except Exception:
        df = pd.read_csv(path, dayfirst=True)
        for col in ("Order Date", "Ship Date"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], dayfirst=True, errors="coerce")

    if "Order Date" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["Order Date"]):
        df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True, errors="coerce")
    if "Ship Date" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["Ship Date"]):
        df["Ship Date"] = pd.to_datetime(df["Ship Date"], dayfirst=True, errors="coerce")

    if "Sales" in df.columns:
        df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")

    return df, path


def check_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Her sütun için eksik değer sayısı, oranı ve veri tipini döndürür."""
    total = len(df)
    missing_count = df.isna().sum()
    missing_pct = (missing_count / total * 100.0) if total > 0 else 0.0
    summary = pd.DataFrame(
        {
            "Sütun": df.columns,
            "Veri Tipi": [str(dt) for dt in df.dtypes],
            "Eksik Sayısı": missing_count.values,
            "Eksik Oranı (%)": np.round(missing_pct.values, 4),
            "Benzersiz Değer": [df[col].nunique(dropna=True) for col in df.columns],
        }
    )
    return summary.sort_values(by="Eksik Sayısı", ascending=False).reset_index(drop=True)


def detect_iqr_outliers(series: pd.Series) -> Dict[str, float | int | pd.Series]:
    """IQR yöntemiyle (Q1 - 1.5*IQR, Q3 + 1.5*IQR) aykırı değerleri tespit eder."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    q1 = float(clean.quantile(0.25))
    q2 = float(clean.quantile(0.50))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    lower_mask = clean < lower_bound
    upper_mask = clean > upper_bound
    outlier_mask = lower_mask | upper_mask
    n_outliers = int(outlier_mask.sum())
    outlier_pct = (n_outliers / len(clean) * 100.0) if len(clean) > 0 else 0.0

    return {
        "Q1": q1,
        "Q2": q2,
        "Q3": q3,
        "IQR": iqr,
        "Alt Sınır": lower_bound,
        "Üst Sınır": upper_bound,
        "Alt Aykırı Sayısı": int(lower_mask.sum()),
        "Üst Aykırı Sayısı": int(upper_mask.sum()),
        "Toplam Aykırı Sayısı": n_outliers,
        "Aykırı Oranı (%)": outlier_pct,
        "mask": outlier_mask,
    }


def preprocess_data(
    filepath: Optional[str | Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Veriyi yükler, temizler, türetilmiş değişkenleri ekler ve ön işleme raporunu döndürür."""
    raw_df, source_path = load_raw_data(filepath)
    raw_rows = len(raw_df)
    missing_before = check_missing_values(raw_df)
    duplicate_rows = int(raw_df.duplicated().sum())

    df = raw_df.copy()

    # Metin sütunlarında baş/son boşluk temizliği
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string").str.strip()

    # Kritik sayısal ve tarih sütunlarında eksik satırları çıkar
    critical_cols = [c for c in ["Sales", "Order Date", "Ship Date"] if c in df.columns]
    df = df.dropna(subset=critical_cols).copy()

    # Postal Code eksik değerlerini doldur (analizi etkilemeyen konum kodu)
    postal_missing_filled = 0
    if "Postal Code" in df.columns:
        postal_missing_filled = int(df["Postal Code"].isna().sum())
        df["Postal Code"] = df["Postal Code"].fillna(-1).astype(int).astype(str)
        df.loc[df["Postal Code"] == "-1", "Postal Code"] = "Bilinmiyor"

    # Tekrarlı satır varsa temizle
    if duplicate_rows > 0:
        df = df.drop_duplicates().copy()

    # Türetilmiş değişkenler
    df["Ship Days"] = (df["Ship Date"] - df["Order Date"]).dt.days.astype(float)
    df["Order Year"] = df["Order Date"].dt.year.astype(int)
    df["Order Month"] = df["Order Date"].dt.month.astype(int)
    df["Log Sales"] = np.log1p(df["Sales"].clip(lower=0))
    df["High Value Line"] = (df["Sales"] >= 200.0).astype(int)

    # Negatif kargoya veriliş süresi kontrolü
    invalid_ship_days = int((df["Ship Days"] < 0).sum())
    if invalid_ship_days > 0:
        df = df[df["Ship Days"] >= 0].copy()

    df = df.reset_index(drop=True)

    # IQR aykırı değer bayrakları (veriden silinmez, raporlanır)
    sales_outliers = detect_iqr_outliers(df["Sales"])
    ship_outliers = detect_iqr_outliers(df["Ship Days"])
    df["Sales_Outlier_IQR"] = (df["Sales"] < sales_outliers["Alt Sınır"]) | (
        df["Sales"] > sales_outliers["Üst Sınır"]
    )

    missing_after = check_missing_values(df)

    try:
        display_source_path = source_path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        display_source_path = str(source_path)

    report: Dict[str, object] = {
        "source_path": display_source_path,
        "raw_rows": raw_rows,
        "n_orders": int(df["Order ID"].nunique()),
        "n_customers": int(df["Customer ID"].nunique()),
        "clean_rows": len(df),
        "dropped_rows": raw_rows - len(df),
        "duplicate_rows": duplicate_rows,
        "postal_missing_filled": postal_missing_filled,
        "invalid_ship_days_removed": invalid_ship_days,
        "date_min": df["Order Date"].min().strftime("%Y-%m-%d"),
        "date_max": df["Order Date"].max().strftime("%Y-%m-%d"),
        "missing_before": missing_before,
        "missing_after": missing_after,
        "sales_outliers": {k: v for k, v in sales_outliers.items() if k != "mask"},
        "ship_days_outliers": {k: v for k, v in ship_outliers.items() if k != "mask"},
        "steps_summary": [
            f"Veri kaynağı okundu: {source_path.name} ({raw_rows:,} satır, {raw_df.shape[1]} sütun).",
            "Order Date ve Ship Date sütunları dayfirst=True ile tarih formatına, Sales sütunu sayısal (float) tipe dönüştürüldü.",
            f"Tekrarlı satır kontrolü yapıldı ({duplicate_rows} tekrarlı satır).",
            f"Postal Code sütunundaki {postal_missing_filled} eksik değer 'Bilinmiyor' etiketiyle işaretlendi; kritik sütunlarda eksik satır sayısı: {raw_rows - len(df)}.",
            "Türetilmiş değişkenler oluşturuldu: Ship Days (kargoya veriliş süresi - gün), Order Year, Order Month, Log Sales, High Value Line (Sales >= 200$).",
            f"IQR yöntemiyle Sales değişkeninde {sales_outliers['Toplam Aykırı Sayısı']:,} (%{sales_outliers['Aykırı Oranı (%)']:.2f}) aykırı gözlem tespit edildi; gerçek yüksek tutarlı satırları temsil ettikleri için silinmeyip raporlandı ve analizlerde çarpıklık/CLT değerlendirmesi yapıldı.",
        ],
    }
    return df, report


def compute_quantitative_stats(
    df: pd.DataFrame,
    cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Nicel değişkenler için zorunlu betimsel istatistikleri hesaplar."""
    target_cols = cols or [c for c in QUANTITATIVE_COLS if c in df.columns]
    rows: List[Dict[str, object]] = []

    for col in target_cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        out_info = detect_iqr_outliers(s)
        rows.append(
            {
                "Değişken": col,
                "N": int(len(s)),
                "Ortalama": float(s.mean()),
                "Medyan (Q2)": float(s.median()),
                "Varyans": float(s.var(ddof=1)),
                "Std. Sapma": float(s.std(ddof=1)),
                "Min": float(s.min()),
                "Q1 (%25)": float(out_info["Q1"]),
                "Q2 (%50)": float(out_info["Q2"]),
                "Q3 (%75)": float(out_info["Q3"]),
                "Max": float(s.max()),
                "IQR": float(out_info["IQR"]),
                "IQR Alt Sınır": float(out_info["Alt Sınır"]),
                "IQR Üst Sınır": float(out_info["Üst Sınır"]),
                "Aykırı Sayısı": int(out_info["Toplam Aykırı Sayısı"]),
                "Aykırı Oranı (%)": float(out_info["Aykırı Oranı (%)"]),
                "Çarpıklık (Skew)": float(s.skew()),
                "Basıklık (Kurt)": float(s.kurt()),
            }
        )

    return pd.DataFrame(rows)


def compute_covariance_matrix(
    df: pd.DataFrame,
    cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Nicel değişkenler arası örneklem kovaryans matrisini (ddof=1) döndürür."""
    target_cols = cols or [c for c in QUANTITATIVE_COLS if c in df.columns]
    return df[target_cols].cov(ddof=1)


def compute_correlation_matrix(
    df: pd.DataFrame,
    cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Nicel değişkenler arası Pearson korelasyon matrisini döndürür."""
    target_cols = cols or [c for c in QUANTITATIVE_COLS if c in df.columns]
    return df[target_cols].corr(method="pearson")


def compute_categorical_summaries(
    df: pd.DataFrame,
    cols: Optional[List[str]] = None,
) -> Dict[str, pd.DataFrame]:
    """Kategorik değişkenler için frekans, oran ve ortalama satış özetlerini döndürür."""
    target_cols = cols or [c for c in CATEGORICAL_COLS if c in df.columns]
    summaries: Dict[str, pd.DataFrame] = {}
    total = len(df)

    for col in target_cols:
        grp = (
            df.groupby(col, dropna=False)
            .agg(
                Frekans=("Sales", "count"),
                Toplam_Satis=("Sales", "sum"),
                Ortalama_Satis=("Sales", "mean"),
                Medyan_Satis=("Sales", "median"),
                Std_Satis=("Sales", "std"),
            )
            .reset_index()
            .sort_values(by="Frekans", ascending=False)
            .reset_index(drop=True)
        )
        grp["Oran (%)"] = grp["Frekans"] / total * 100.0 if total > 0 else 0.0
        grp = grp[
            [
                col,
                "Frekans",
                "Oran (%)",
                "Toplam_Satis",
                "Ortalama_Satis",
                "Medyan_Satis",
                "Std_Satis",
            ]
        ].rename(
            columns={
                "Toplam_Satis": "Toplam Satış ($)",
                "Ortalama_Satis": "Ortalama Satış ($)",
                "Medyan_Satis": "Medyan Satış ($)",
                "Std_Satis": "Std. Sapma ($)",
            }
        )
        summaries[col] = grp

    return summaries


def get_full_descriptive_bundle(filepath: Optional[str | Path] = None) -> Dict[str, object]:
    """Tüm ön işleme ve betimsel istatistik çıktılarını tek sözlükte döndürür."""
    df, report = preprocess_data(filepath)
    quant_stats = compute_quantitative_stats(df)
    cov_matrix = compute_covariance_matrix(df)
    corr_matrix = compute_correlation_matrix(df)
    cat_summaries = compute_categorical_summaries(df)
    return {
        "df": df,
        "report": report,
        "quant_stats": quant_stats,
        "cov_matrix": cov_matrix,
        "corr_matrix": corr_matrix,
        "cat_summaries": cat_summaries,
    }


if __name__ == "__main__":
    bundle = get_full_descriptive_bundle()
    print("=== ÖN İŞLEME ÖZETİ ===")
    for step in bundle["report"]["steps_summary"]:
        print("-", step)
    print("\n=== NİCEL BETİMSEL İSTATİSTİKLER ===")
    print(bundle["quant_stats"].to_string(index=False))
    print("\n=== KOVARYANS MATRİSİ ===")
    print(bundle["cov_matrix"].round(4))
    print("\n=== KATEGORİK ÖZET: Category ===")
    print(bundle["cat_summaries"]["Category"].to_string(index=False))
