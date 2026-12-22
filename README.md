# BLM2011 İstatistik ve Olasılık Hesapları — Hipotez Testleri Projesi

Bu proje, Superstore Sales (`train.csv`, 9.800 gözlem) veri seti üzerinde veri ön işleme, betimsel istatistikler, ders formülleriyle 5 zorunlu hipotez testinin 11 adımlık çözümü, `scipy` / `statsmodels` doğrulaması, $\alpha \in \{0.01, 0.05, 0.10\}$ karşılaştırması ve interaktif Streamlit arayüzünü içerir.

## Proje Yapısı

```text
istatistik/
├── app.py                  # Streamlit arayüzü (4 sekme)
├── requirements.txt        # Python bağımlılıkları
├── README.md               # Kurulum ve kullanım kılavuzu
├── data/
│   └── train.csv           # Superstore Sales veri seti (9.800 satır)
├── src/
│   ├── __init__.py
│   ├── preprocess.py       # Veri okuma (dayfirst=True), eksik/aykırı kontrol, betimsel istatistikler & kovaryans
│   ├── stats_manual.py     # 5 zorunlu testin manuel ders formülleri, 11 adımlık çıktı ve α karar tablosu
│   ├── stats_verify.py     # scipy & statsmodels doğrulaması ve fark tablosu
│   └── plots.py            # Histogram+boxplot, kategorik grafikler ve 5 teorik dağılım PNG üreticisi
└── outputs/
    ├── descriptive_stats.csv
    ├── covariance_matrix.csv
    ├── alpha_comparison.csv
    ├── verification_comparison.csv
    └── plots/              # Tüm yüksek çözünürlüklü PNG grafikler
```

## Kurulum

```powershell
pip install -r requirements.txt
```

## Çalıştırma

### 1. Streamlit Arayüzü

```powershell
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

## Veri Kaynağı Notu

`src/preprocess.py`, veri dosyasını sırasıyla şu konumlardan arar:
1. `C:\Users\SEMA\Desktop\train.csv`
2. `data/train.csv`
3. `train.csv`

Veri `pd.read_csv(..., parse_dates=["Order Date", "Ship Date"], dayfirst=True)` ile okunur ve `Sales` sütunu `pd.to_numeric(..., errors="coerce")` ile sayısal tipe dönüştürülür.

## Uygulanan 5 Zorunlu Hipotez Testi

| # | Test | Yön | Varsayılan Araştırma Sorusu |
|---|---|---|---|
| 1 | Tek Örneklem Ortalama t-Testi | Çift Yönlü | Ortalama sipariş satış tutarı (`Sales`) 220 dolardan farklı mıdır? |
| 2 | Tek Örneklem Oran z-Testi | Çift Yönlü | Yüksek tutarlı siparişlerin (`Sales ≥ 200$`) oranı %25'ten farklı mıdır? |
| 3 | Bağımsız İki Örneklem t-Testi (Welch) | Tek Yönlü (Sağ) | `Technology` kategorisinin ortalama satışı `Furniture` kategorisinden yüksek midir? |
| 4 | Bağımlı İki Örneklem t-Testi | Tek Yönlü (Sağ) | 2017 ve 2018'de alışveriş yapan aynı müşterilerin (`n = 552`) yıllık toplam harcaması 2018'de artmış mıdır? |
| 5 | İki Örneklem Oran z-Testi | Tek Yönlü (Sol) | `Corporate` segmentindeki hızlı teslimat (`Ship Days ≤ 2 gün`) oranı `Consumer` segmentinden düşük müdür? |
