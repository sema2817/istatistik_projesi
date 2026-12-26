# BLM2011 İstatistik ve Olasılık Hesapları — Hipotez Testleri Projesi

Bu proje, Superstore Sales (`train.csv`, 9,800 gözlem) veri seti üzerinde veri ön işleme, betimsel istatistikler, formüllerle 5 zorunlu hipotez testinin 11 adımlık çözümü, `scipy` / `statsmodels` doğrulaması, $\alpha \in \{0.01, 0.05, 0.10\}$ karşılaştırması ve interaktif Streamlit arayüzünü içerir.

## Proje Yapısı

```text
istatistik/
├── app.py                  # Streamlit arayüzü (4 sekme)
├── requirements.txt        # Python bağımlılıkları
├── README.md               # Kurulum ve kullanım kılavuzu
├── data/
│   └── train.csv           # Superstore Sales veri seti (9,800 satır)
├── src/
│   ├── __init__.py
│   ├── preprocess.py       # Veri okuma (dayfirst=True), eksik/aykırı kontrol, betimsel istatistikler & kovaryans
│   ├── stats_manual.py     # 5 zorunlu testin manuel formülleri, 11 adımlık çıktı ve α karar tablosu
│   ├── stats_verify.py     # scipy & statsmodels doğrulaması ve fark tablosu
│   └── plots.py            # Histogram+boxplot, kategorik grafikler ve 5 teorik dağılım PNG üreticisi
├── rapor/
│   ├── build_report_docx.py            # Word raporunu üreten betik
│   ├── BLM2011_Proje_Raporu.docx
│   └── BLM2011_Proje_Raporu.pdf
└── outputs/
    ├── descriptive_stats.csv
    ├── covariance_matrix.csv
    ├── alpha_comparison.csv
    ├── verification_comparison.csv
    ├── unit_check.csv                  # Testlerin farklı gözlem birimiyle tekrarı
    ├── paired_descriptive_stats.csv    # T4 eşleştirilmiş serilerinin betimsel istatistikleri
    └── plots/              # Tüm yüksek çözünürlüklü PNG grafikler
```

## Kurulum

```powershell
pip install -r requirements.txt
```

## Çalıştırma

### 1. Streamlit Arayüzü

```powershell
cd <proje_klasoru>
streamlit run app.py
```

```bash
cd <proje_klasoru>
streamlit run app.py
```

Arayüz 4 ana sekmeden oluşur:

- **Veri & Betimsel:** Veri kaynağı bilgisi, ön işleme adımları, eksik/aykırı değer analizi, nicel betimsel istatistikler, kovaryans matrisi ve kategorik özetler.
- **Test Seçimi:** 5 zorunlu hipotez testinden birini seçip varsayılan proje senaryosunu veya özel parametreleri çalıştırma, 11 adımlık çıktı, $\alpha$ karar tablosu, kütüphane doğrulaması ve teorik dağılım grafiği.
- **Alpha Karşılaştırma:** Tüm 5 testin $\alpha \in \{0.01, 0.05, 0.10\}$ karar matrisi, anlamlılık düzeyi değişiminin etkisi ve manuel vs. `scipy`/`statsmodels` doğrulama tablosu.
- **Grafikler:** Histogram + Boxplot, kategorik grafikler, 5 teorik dağılım grafiği ve tek tıkla `outputs/plots/` klasörüne PNG kaydetme.

### 2. Komut Satırından Doğrulama ve Tüm Çıktıları Üretme

```powershell
python -m src.preprocess
python -m src.stats_manual
python -m src.stats_verify
python -m src.plots
```

### 3. Word Raporunu Üretme

Önce `python -m src.plots` çalıştırılmalıdır; rapor bu komutun ürettiği CSV ve PNG dosyalarını kullanır.

```powershell
python rapor/build_report_docx.py
```

PDF, üretilen `.docx` dosyasından Word ile dışa aktarılır.

## Veri Kaynağı Notu

`src/preprocess.py` içindeki `resolve_data_path()` fonksiyonu veri dosyasını şu sırayla arar:

1. Verildiyse özel yol (`filepath` parametresi veya Streamlit kenar çubuğundaki _Özel CSV Yolu_ alanı)
2. `data/train.csv`
3. `train.csv`

Veri `pd.read_csv(..., parse_dates=["Order Date", "Ship Date"], dayfirst=True)` ile okunur ve `Sales` sütunu `pd.to_numeric(..., errors="coerce")` ile sayısal tipe dönüştürülür.

## Uygulanan 5 Zorunlu Hipotez Testi

| #   | Test                          | Yön             | Varsayılan Araştırma Sorusu                                                                                                                             |
| --- | ----------------------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Tek Örneklem Ortalama t-Testi | Çift Yönlü      | Sipariş satırlarının ortalama tutarı (`Sales`) 220 dolardan farklı mıdır?                                                                               |
| 2   | Tek Örneklem Oran z-Testi     | Çift Yönlü      | Yüksek tutarlı satırların (`Sales ≥ 200$`) oranı %25'ten farklı mıdır?                                                                                  |
| 3   | Bağımsız İki Örneklem t-Testi | Tek Yönlü (Sağ) | `Technology` satırlarının ortalama tutarı `Furniture` satırlarından yüksek midir?                                                                       |
| 4   | Bağımlı İki Örneklem t-Testi  | Tek Yönlü (Sağ) | 2017 ve 2018'de alışveriş yapan aynı müşterilerin (`n = 552`) yıllık toplam harcaması 2018'de artmış mıdır?                                             |
| 5   | İki Örneklem Oran z-Testi     | Tek Yönlü (Sol) | 2 gün içinde kargoya verilen siparişlerin (`Ship Days ≤ 2`) oranı `Corporate` segmentinde `Consumer` segmentinden düşük müdür? (gözlem birimi: sipariş) |

## Veri Seti Kaynağı

- **Kaggle:** [Superstore Sales Forecasting Dataset (`rohitsahoo/sales-forecasting`)](https://www.kaggle.com/datasets/rohitsahoo/sales-forecasting)
- **Kısa Kaynak Notu:** Veri seti, ABD genelinde 2015–2018 yılları arasında gerçekleşen 4,922 perakende siparişin 9,800 satırını (`Order Date`, `Ship Date`, `Ship Mode`, `Segment`, `Region`, `Category`, `Sub-Category`, `Sales` vb.) içeren açık erişimli Superstore satış verisidir.
