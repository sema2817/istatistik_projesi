"""BLM2011 İstatistik ve Olasılık Hesapları — ReportLab PDF Rapor Üretim Betiği.

Tüm sayısal metrikleri doğrudan outputs/*.csv dosyalarından ve src/ modüllerinden okur;
yaklaşık 10 sayfalık dengeli, Türkçe TTF fontlu, 2'li grafik ızgaralı akademik PDF üretir.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
from xml.sax.saxutils import escape

import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, StyleSheet1, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import get_full_descriptive_bundle
from src.stats_manual import ALT_LABELS_TR, run_all_default_tests
from src.stats_verify import verify_all_tests

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORT_DIR = PROJECT_ROOT / "rapor"
PDF_OUTPUT_PATH = REPORT_DIR / "BLM2011_Proje_Raporu.pdf"

AUTHORS_SHORT = "Sema Almasri (26011603)  •  Betül Temiz (24011043)"
KAGGLE_URL = "https://www.kaggle.com/datasets/rohitsahoo/sales-forecasting"

# Akademik renk paleti
NAVY = colors.HexColor("#1B365D")
SLATE = colors.HexColor("#2C3E50")
BLUE_ACCENT = colors.HexColor("#2563EB")
LIGHT_BG = colors.HexColor("#F1F5F9")
ZEBRA_BG = colors.HexColor("#F8FAFC")
BORDER_GRAY = colors.HexColor("#CBD5E1")
TEXT_DARK = colors.HexColor("#1E293B")
MUTED_GRAY = colors.HexColor("#64748B")
REJECT_BG = colors.HexColor("#FEE2E2")
REJECT_TXT = colors.HexColor("#991B1B")
FAIL_BG = colors.HexColor("#DCFCE7")
FAIL_TXT = colors.HexColor("#166534")
CALLOUT_BG = colors.HexColor("#EFF6FF")


def register_turkish_fonts() -> Tuple[str, str]:
    """Türkçe karakterleri ve matematik sembollerini destekleyen TTF fontlarını kaydeder."""
    mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    dejavu_regular = mpl_ttf / "DejaVuSans.ttf"
    dejavu_bold = mpl_ttf / "DejaVuSans-Bold.ttf"
    dejavu_italic = mpl_ttf / "DejaVuSans-Oblique.ttf"
    dejavu_bi = mpl_ttf / "DejaVuSans-BoldOblique.ttf"
    dejavu_mono = mpl_ttf / "DejaVuSansMono.ttf"

    if dejavu_regular.exists() and dejavu_bold.exists():
        pdfmetrics.registerFont(TTFont("ReportSans", str(dejavu_regular)))
        pdfmetrics.registerFont(TTFont("ReportSans-Bold", str(dejavu_bold)))
        pdfmetrics.registerFont(
            TTFont("ReportSans-Italic", str(dejavu_italic if dejavu_italic.exists() else dejavu_regular))
        )
        pdfmetrics.registerFont(
            TTFont("ReportSans-BoldItalic", str(dejavu_bi if dejavu_bi.exists() else dejavu_bold))
        )
        registerFontFamily(
            "ReportSans",
            normal="ReportSans",
            bold="ReportSans-Bold",
            italic="ReportSans-Italic",
            boldItalic="ReportSans-BoldItalic",
        )
        if dejavu_mono.exists():
            pdfmetrics.registerFont(TTFont("ReportMono", str(dejavu_mono)))
            return "ReportSans", "ReportMono"
        return "ReportSans", "ReportSans"

    win_fonts = Path(r"C:\Windows\Fonts")
    for reg, bold, ital, bi in [
        ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
        ("calibri.ttf", "calibrib.ttf", "calibrii.ttf", "calibriz.ttf"),
    ]:
        if (win_fonts / reg).exists() and (win_fonts / bold).exists():
            pdfmetrics.registerFont(TTFont("ReportSans", str(win_fonts / reg)))
            pdfmetrics.registerFont(TTFont("ReportSans-Bold", str(win_fonts / bold)))
            pdfmetrics.registerFont(
                TTFont("ReportSans-Italic", str(win_fonts / (ital if (win_fonts / ital).exists() else reg)))
            )
            pdfmetrics.registerFont(
                TTFont("ReportSans-BoldItalic", str(win_fonts / (bi if (win_fonts / bi).exists() else bold)))
            )
            registerFontFamily(
                "ReportSans",
                normal="ReportSans",
                bold="ReportSans-Bold",
                italic="ReportSans-Italic",
                boldItalic="ReportSans-BoldItalic",
            )
            return "ReportSans", "ReportSans"

    raise FileNotFoundError("Türkçe destekli TrueType (.ttf) yazı tipi bulunamadı.")


def build_styles(font_sans: str, font_mono: str) -> StyleSheet1:
    """Dengeli 10 sayfalık akademik rapor için tipografi stillerini oluşturur."""
    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            "CoverBadge",
            fontName=f"{font_sans}-Bold",
            fontSize=9.8,
            leading=13,
            alignment=TA_CENTER,
            textColor=BLUE_ACCENT,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            "CoverTitle",
            fontName=f"{font_sans}-Bold",
            fontSize=20,
            leading=26,
            alignment=TA_CENTER,
            textColor=NAVY,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            "CoverSubtitle",
            fontName=font_sans,
            fontSize=12,
            leading=16,
            alignment=TA_CENTER,
            textColor=SLATE,
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            "SectionH1",
            fontName=f"{font_sans}-Bold",
            fontSize=13.5,
            leading=18,
            textColor=NAVY,
            spaceBefore=12,
            spaceAfter=4,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            "SectionH2",
            fontName=f"{font_sans}-Bold",
            fontSize=10.5,
            leading=14.5,
            textColor=BLUE_ACCENT,
            spaceBefore=9,
            spaceAfter=4,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            "BodyTR",
            fontName=font_sans,
            fontSize=9.2,
            leading=13.6,
            textColor=TEXT_DARK,
            alignment=TA_JUSTIFY,
            spaceAfter=5.5,
        )
    )
    styles.add(
        ParagraphStyle(
            "BulletTR",
            fontName=font_sans,
            fontSize=9.0,
            leading=13.2,
            textColor=TEXT_DARK,
            leftIndent=14,
            firstLineIndent=-8,
            spaceAfter=3.2,
        )
    )
    styles.add(
        ParagraphStyle(
            "CaptionTR",
            fontName=f"{font_sans}-Italic",
            fontSize=7.8,
            leading=10.5,
            textColor=MUTED_GRAY,
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            "TblHeader",
            fontName=f"{font_sans}-Bold",
            fontSize=7.7,
            leading=9.8,
            textColor=colors.white,
            alignment=TA_CENTER,
        )
    )
    styles.add(
        ParagraphStyle(
            "TblCell",
            fontName=font_sans,
            fontSize=7.6,
            leading=10.0,
            textColor=TEXT_DARK,
            alignment=TA_LEFT,
        )
    )
    styles.add(
        ParagraphStyle(
            "TblCellCenter",
            fontName=font_sans,
            fontSize=7.6,
            leading=10.0,
            textColor=TEXT_DARK,
            alignment=TA_CENTER,
        )
    )
    styles.add(
        ParagraphStyle(
            "TblCellRight",
            fontName=font_sans,
            fontSize=7.6,
            leading=10.0,
            textColor=TEXT_DARK,
            alignment=TA_RIGHT,
        )
    )
    styles.add(
        ParagraphStyle(
            "TblCellBold",
            fontName=f"{font_sans}-Bold",
            fontSize=7.6,
            leading=10.0,
            textColor=NAVY,
            alignment=TA_LEFT,
        )
    )
    styles.add(
        ParagraphStyle(
            "CalloutText",
            fontName=font_sans,
            fontSize=8.8,
            leading=12.8,
            textColor=TEXT_DARK,
            alignment=TA_JUSTIFY,
        )
    )
    return styles


def make_callout(html_text: str, styles: StyleSheet1, width: float, bg=CALLOUT_BG, border=BLUE_ACCENT) -> Table:
    """Vurgulu bilgi kutusu oluşturur."""
    tbl = Table([[Paragraph(html_text, styles["CalloutText"])]], colWidths=[width])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                ("LINEBEFORE", (0, 0), (0, -1), 2.8, border),
                ("TOPPADDING", (0, 0), (-1, -1), 5.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return tbl


def make_styled_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float],
    styles: StyleSheet1,
    alignments: Sequence[str] | None = None,
    highlight_decision_cols: Sequence[int] | None = None,
) -> Table:
    """Sayfa kırılmalarında başlık satırını tekrarlayan (repeatRows=1) tablo üretir."""
    align_map = {
        "L": styles["TblCell"],
        "C": styles["TblCellCenter"],
        "R": styles["TblCellRight"],
        "B": styles["TblCellBold"],
    }
    col_aligns = alignments or ["L"] * len(headers)

    data: List[List[Paragraph]] = [
        [Paragraph(escape(str(h)), styles["TblHeader"]) for h in headers]
    ]
    extra_cmds: List[Tuple[Any, ...]] = []

    for r_idx, row in enumerate(rows, start=1):
        p_row: List[Paragraph] = []
        for c_idx, val in enumerate(row):
            txt = escape(str(val)).replace("\n", "<br/>")
            st = align_map.get(col_aligns[c_idx], styles["TblCell"])
            p_row.append(Paragraph(txt, st))
            if highlight_decision_cols and c_idx in highlight_decision_cols:
                sval = str(val)
                if "Reddedilemez" in sval or "Ret Yok" in sval:
                    extra_cmds.append(("BACKGROUND", (c_idx, r_idx), (c_idx, r_idx), FAIL_BG))
                    extra_cmds.append(("TEXTCOLOR", (c_idx, r_idx), (c_idx, r_idx), FAIL_TXT))
                elif "H₀ Red" in sval:
                    extra_cmds.append(("BACKGROUND", (c_idx, r_idx), (c_idx, r_idx), REJECT_BG))
                    extra_cmds.append(("TEXTCOLOR", (c_idx, r_idx), (c_idx, r_idx), REJECT_TXT))
        data.append(p_row)

    tbl = Table(data, colWidths=list(col_widths), repeatRows=1)
    base_cmds: List[Tuple[Any, ...]] = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ZEBRA_BG]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.2),
    ]
    tbl.setStyle(TableStyle(base_cmds + extra_cmds))
    return tbl


def scaled_image(img_path: Path, max_width: float, max_height: float) -> Image:
    """Görselin en-boy oranını koruyarak taşmadan sığacak ReportLab Image nesnesi döndürür."""
    if not img_path.exists():
        raise FileNotFoundError(f"Grafik dosyası bulunamadı: {img_path}")
    iw, ih = ImageReader(str(img_path)).getSize()
    scale = min(max_width / float(iw), max_height / float(ih))
    img = Image(str(img_path), width=iw * scale, height=ih * scale)
    img.hAlign = "CENTER"
    return img


def make_image_pair(
    left_item: Tuple[Path, str],
    right_item: Tuple[Path, str],
    total_width: float,
    max_img_height: float,
    styles: StyleSheet1,
) -> KeepTogether:
    """İki PNG grafiğini altyazılarıyla 2'li ızgara (yan yana) biçiminde yerleştirir."""
    col_w = total_width / 2.0
    img_w = col_w - 0.35 * cm

    l_path, l_cap = left_item
    r_path, r_cap = right_item

    tbl = Table(
        [
            [scaled_image(l_path, img_w, max_img_height), scaled_image(r_path, img_w, max_img_height)],
            [Paragraph(escape(l_cap), styles["CaptionTR"]), Paragraph(escape(r_cap), styles["CaptionTR"])],
        ],
        colWidths=[col_w, col_w],
    )
    tbl.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
                ("VALIGN", (0, 1), (-1, 1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    return KeepTogether([tbl, Spacer(1, 2)])


def section_heading(title: str, styles: StyleSheet1, width: float) -> List[Any]:
    return [
        Paragraph(escape(title), styles["SectionH1"]),
        HRFlowable(width=width, thickness=0.9, color=BLUE_ACCENT, spaceBefore=0, spaceAfter=4.5),
    ]


def add_page_chrome(canvas: Any, doc: Any) -> None:
    """Kapak dışındaki sayfalara yazar bilgili üst ve alt bilgi çizer."""
    page_num = canvas.getPageNumber()
    if page_num == 1:
        return
    canvas.saveState()
    w, h = A4
    canvas.setStrokeColor(BORDER_GRAY)
    canvas.setLineWidth(0.55)
    canvas.line(doc.leftMargin, h - 1.15 * cm, w - doc.rightMargin, h - 1.15 * cm)
    canvas.setFont("ReportSans", 7.4)
    canvas.setFillColor(MUTED_GRAY)
    canvas.drawString(doc.leftMargin, h - 1.00 * cm, "BLM2011 İstatistik ve Olasılık Hesapları — Hipotez Testleri Projesi")
    canvas.drawRightString(w - doc.rightMargin, h - 1.00 * cm, "Superstore Sales (train.csv)")

    canvas.line(doc.leftMargin, 1.15 * cm, w - doc.rightMargin, 1.15 * cm)
    canvas.drawString(doc.leftMargin, 0.78 * cm, AUTHORS_SHORT)
    canvas.drawRightString(w - doc.rightMargin, 0.78 * cm, f"Sayfa {page_num}")
    canvas.restoreState()


def load_all_project_data() -> Dict[str, Any]:
    """Tüm gerçek CSV çıktılarını ve Python modül sonuçlarını okuyup tutarlılık kontrolü yapar."""
    desc_csv = pd.read_csv(OUTPUTS_DIR / "descriptive_stats.csv")
    cov_csv = pd.read_csv(OUTPUTS_DIR / "covariance_matrix.csv", index_col=0)
    alpha_csv = pd.read_csv(OUTPUTS_DIR / "alpha_comparison.csv")
    verify_csv = pd.read_csv(OUTPUTS_DIR / "verification_comparison.csv")

    bundle = get_full_descriptive_bundle()
    manual_results = run_all_default_tests(bundle["df"], alpha=0.05)
    live_verify = verify_all_tests(manual_results)

    for idx, row in verify_csv.iterrows():
        live_row = live_verify.iloc[idx]
        assert abs(float(row["Manuel İstatistik"]) - float(live_row["Manuel İstatistik"])) < 1e-12
        assert abs(float(row["Manuel p-değeri"]) - float(live_row["Manuel p-değeri"])) < 1e-12

    return {
        "desc_csv": desc_csv,
        "cov_csv": cov_csv,
        "alpha_csv": alpha_csv,
        "verify_csv": verify_csv,
        "bundle": bundle,
        "manual_results": manual_results,
    }


def _short_dir(label: str) -> str:
    if "Çift" in label:
        return "Çift Yönlü"
    if "Sağ" in label:
        return "Sağ Kuyruk"
    if "Sol" in label:
        return "Sol Kuyruk"
    return label


def _short_dec(val: str) -> str:
    return "H₀ Red" if str(val).strip() == "H₀ Red" else "Ret Yok"


def build_report(output_pdf: Path = PDF_OUTPUT_PATH) -> Path:
    """8 bölümlük, ~10 sayfalık BLM2011 proje raporunu PDF olarak üretir."""
    font_sans, font_mono = register_turkish_fonts()
    styles = build_styles(font_sans, font_mono)
    data = load_all_project_data()

    desc_csv: pd.DataFrame = data["desc_csv"]
    cov_csv: pd.DataFrame = data["cov_csv"]
    alpha_csv: pd.DataFrame = data["alpha_csv"]
    verify_csv: pd.DataFrame = data["verify_csv"]
    bundle: Dict[str, Any] = data["bundle"]
    manual_results: Dict[str, Dict[str, Any]] = data["manual_results"]

    report_meta: Dict[str, Any] = bundle["report"]
    corr_df: pd.DataFrame = bundle["corr_matrix"]
    cat_summaries: Dict[str, pd.DataFrame] = bundle["cat_summaries"]

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=A4,
        leftMargin=1.70 * cm,
        rightMargin=1.70 * cm,
        topMargin=1.65 * cm,
        bottomMargin=1.65 * cm,
        title="BLM2011 İstatistik ve Olasılık Hesapları — Hipotez Testleri Projesi Raporu",
        author="Sema Almasri (26011603), Betül Temiz (24011043)",
    )
    W = doc.width
    story: List[Any] = []

    sales_row = desc_csv.loc[desc_csv["Değişken"] == "Sales"].iloc[0]
    ship_row = desc_csv.loc[desc_csv["Değişken"] == "Ship Days"].iloc[0]
    max_stat_diff = float(verify_csv["İstatistik Farkı |Δ|"].max())
    max_p_diff = float(verify_csv["p-değeri Farkı |Δ|"].max())
    alpha_sensitive_count = int((alpha_csv["α Duyarlılığı"] == "Karar Değişiyor").sum())

    # =========================================================================
    # KAPAK SAYFASI (Sayfa 1)
    # =========================================================================
    story.append(Spacer(1, 0.75 * cm))
    story.append(Paragraph("YILDIZ TEKNİK ÜNİVERSİTESİ — BİLGİSAYAR MÜHENDİSLİĞİ BÖLÜMÜ", styles["CoverBadge"]))
    story.append(HRFlowable(width=W * 0.58, thickness=1.5, color=BLUE_ACCENT, spaceBefore=2, spaceAfter=14, hAlign="CENTER"))
    story.append(Paragraph("BLM2011 İstatistik ve Olasılık Hesapları", styles["CoverTitle"]))
    story.append(Paragraph("Hipotez Testleri Projesi Raporu", styles["CoverSubtitle"]))
    story.append(Spacer(1, 0.35 * cm))

    cover_rows = [
        ["Ders", "BLM2011 İstatistik ve Olasılık Hesapları"],
        ["Proje", "Hipotez Testleri Projesi (5 Zorunlu Test + 11 Adımlık Manuel Çözüm & Doğrulama)"],
        ["Öğrenciler", "Sema Almasri (26011603)\nBetül Temiz (24011043)"],
        ["Veri Seti", "Superstore Sales Forecasting Dataset (rohitsahoo/sales-forecasting)"],
        ["Veri Dosyası", f"train.csv ({report_meta['clean_rows']:,} gözlem, {report_meta['date_min']} – {report_meta['date_max']})"],
        ["Veri Kaynağı", KAGGLE_URL],
        ["Tarih", "Aralık 2026"],
    ]
    cover_tbl = Table(
        [
            [
                Paragraph(f"<b>{escape(k)}</b>", styles["TblCellBold"]),
                Paragraph(escape(v).replace("\n", "<br/>"), styles["TblCell"]),
            ]
            for k, v in cover_rows
        ],
        colWidths=[W * 0.24, W * 0.76],
    )
    cover_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
                ("BACKGROUND", (1, 0), (1, -1), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.55, BORDER_GRAY),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(cover_tbl)
    story.append(Spacer(1, 0.55 * cm))

    story.append(
        make_callout(
            f"<b>Yönetici Özeti:</b> Bu raporda Superstore Sales (<code>train.csv</code>, N = {report_meta['clean_rows']:,}) "
            f"veri seti üzerinde veri ön işleme, nicel/kategorik betimsel istatistikler, değişkenler arası kovaryans "
            f"analizi ve BLM2011 kapsamında zorunlu 5 hipotez testi (çift yönlü, sağ kuyruk ve sol kuyruk) ders "
            f"formülleriyle 11 adımda uygulanmıştır. Tüm manuel hesaplamalar <b>scipy</b> ve <b>statsmodels</b> ile "
            f"doğrulanmış; en büyük istatistik farkı <b>{max_stat_diff:.2e}</b> ve en büyük p-değeri farkı "
            f"<b>{max_p_diff:.2e}</b> olarak belirlenmiştir. α ∈ {{0.01, 0.05, 0.10}} karşılaştırmasında 5 testin "
            f"<b>{alpha_sensitive_count}</b> tanesinde anlamlılık düzeyine göre istatistiksel karar değişmektedir.",
            styles,
            W,
        )
    )
    story.append(Spacer(1, 0.5 * cm))

    story.append(
        make_styled_table(
            headers=["Gözlem (N)", "Ortalama Sales", "Medyan Sales", "Sales IQR Aykırı", "Max |Δ Stat|", "Max |Δ p|"],
            rows=[
                [
                    f"{int(sales_row['N']):,}",
                    f"${float(sales_row['Ortalama']):,.2f}",
                    f"${float(sales_row['Medyan (Q2)']):,.2f}",
                    f"{int(sales_row['Aykırı Sayısı']):,} (%{float(sales_row['Aykırı Oranı (%)']):.2f})",
                    f"{max_stat_diff:.2e}",
                    f"{max_p_diff:.2e}",
                ]
            ],
            col_widths=[W * 0.14, W * 0.17, W * 0.16, W * 0.21, W * 0.16, W * 0.16],
            styles=styles,
            alignments=["C", "C", "C", "C", "C", "C"],
        )
    )
    story.append(Spacer(1, 0.55 * cm))

    story.append(
        make_styled_table(
            headers=["Bölüm", "İçerik Kapsamı"],
            rows=[
                ["1. Veri Seti Tanıtımı ve Ön İşleme", "Veri kaynağı, göreli data/train.csv ve train.csv çözümlemesi, dayfirst=True, eksik/aykırı analizi"],
                ["2. Araştırma Soruları ve Hipotezler", "5 zorunlu hipotez testinin H₀ / H₁ ifadeleri ve kuyruk yönleri"],
                ["3. Yöntemler ve Formüller", "11 adımlık manuel test mantığı, df/varyans kabulleri, scipy/statsmodels doğrulaması"],
                ["4. Hesaplama Sonuçları ve Grafikler", "Betimsel tablolar, kovaryans/korelasyon, α karar matrisi ve 2'li ızgarada 10 PNG grafik"],
                ["5. Bulguların Yorumu", "≤ 4.44e-16 doğrulama uyumu, α duyarlılığı ve bağımlı t-testi (n=552, p=0.0529) sınır etkisi"],
                ["6. Kaynakça ve Depo Bilgileri", "Kaggle ve resmi kütüphane kaynakları, Streamlit arayüz ve README kullanım özeti"],
                ["7. Katkı Dağılımı ve Araç Kullanımı", "Sema Almasri (26011603) ve Betül Temiz (24011043) iş bölümü, araç ve yapay zeka kontrol notu"],
            ],
            col_widths=[W * 0.35, W * 0.65],
            styles=styles,
            alignments=["B", "L"],
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # BÖLÜM 1: VERİ SETİ TANITIMI VE ÖN İŞLEME
    # =========================================================================
    story.extend(section_heading("1. Veri Seti Tanıtımı ve Ön İşleme", styles, W))
    story.append(
        Paragraph(
            f"Projede Kaggle üzerinde açık erişimli <b>Superstore Sales Forecasting Dataset</b> "
            f"(<code>rohitsahoo/sales-forecasting</code>, dosya: <code>train.csv</code>) kullanılmıştır. Veri seti ABD "
            f"perakende satışlarına ait <b>{report_meta['date_min']}</b> – <b>{report_meta['date_max']}</b> dönemi "
            f"<b>{report_meta['raw_rows']:,}</b> sipariş satırını ve 18 ham sütunu içermektedir. Proje taşınabilirliğini "
            f"sağlamak için <code>src/preprocess.py</code> içindeki <code>resolve_data_path()</code> fonksiyonu kişisel "
            f"mutlak yollar yerine proje köküne (<code>PROJECT_ROOT</code>) bağlı göreli yolları sırasıyla kontrol eder: "
            f"(1) açıkça verilen özel <code>filepath</code>, (2) <code>data/train.csv</code> ve (3) <code>train.csv</code>; "
            f"dosya bulunamazsa açık bir <code>FileNotFoundError</code> fırlatır.",
            styles["BodyTR"],
        )
    )
    story.append(
        Paragraph(
            f"<b>Veri Okuma, Eksik ve Aykırı Değer Kontrolü:</b> Tarih sütunları "
            f"<code>pd.read_csv(..., parse_dates=['Order Date', 'Ship Date'], dayfirst=True)</code> ile gün/ay/yıl "
            f"biçiminde okunmuş, <code>Sales</code> sütunu <code>pd.to_numeric(..., errors='coerce')</code> ile sayısal "
            f"tipe dönüştürülmüştür. Veri setinde <b>{report_meta['duplicate_rows']}</b> tekrarlı satır bulunmakta olup "
            f"kritik sütunlarda (<code>Sales</code>, <code>Order Date</code>, <code>Ship Date</code>) eksik gözlem "
            f"yoktur (N = {report_meta['clean_rows']:,}). Yalnızca <code>Postal Code</code> sütunundaki "
            f"<b>{report_meta['postal_missing_filled']}</b> eksik kayıt satır kaybı olmadan <code>'Bilinmiyor'</code> "
            f"etiketiyle işaretlenmiştir. Analiz için <code>Ship Days</code> (teslimat günü), <code>Order Year</code>, "
            f"<code>Order Month</code>, <code>Log Sales</code> ve <code>High Value Order (Sales ≥ $200)</code> "
            f"türetilmiştir. IQR yöntemine göre <code>Sales</code> değişkeninde (Q1 = ${float(sales_row['Q1 (%25)']):.2f}, "
            f"Q3 = ${float(sales_row['Q3 (%75)']):.2f}, üst sınır = ${float(sales_row['IQR Üst Sınır']):.2f}) "
            f"<b>{int(sales_row['Aykırı Sayısı']):,}</b> (<b>%{float(sales_row['Aykırı Oranı (%)']):.2f}</b>) aykırı "
            f"gözlem tespit edilmiştir; gerçek yüksek tutarlı siparişleri temsil ettiklerinden silinmeyip CLT ve "
            f"logaritmik dönüşüm grafiği ile değerlendirilmiştir. <code>Ship Days</code> (ort. "
            f"{float(ship_row['Ortalama']):.2f} gün) değişkeninde aykırı değer ({int(ship_row['Aykırı Sayısı'])}) yoktur.",
            styles["BodyTR"],
        )
    )

    cat_rows: List[List[str]] = []
    for cat_name in ("Category", "Segment", "Region", "Ship Mode"):
        for _, r in cat_summaries[cat_name].iterrows():
            cat_rows.append(
                [
                    cat_name,
                    str(r[cat_name]),
                    f"{int(r['Frekans']):,}",
                    f"%{float(r['Oran (%)']):.2f}",
                    f"${float(r['Toplam Satış ($)']):,.2f}",
                    f"${float(r['Ortalama Satış ($)']):,.2f}",
                    f"${float(r['Medyan Satış ($)']):,.2f}",
                ]
            )
    story.append(
        make_styled_table(
            headers=["Değişken", "Sınıf", "Frekans", "Oran", "Toplam Satış", "Ort. Satış", "Medyan Satış"],
            rows=cat_rows,
            col_widths=[W * 0.14, W * 0.18, W * 0.10, W * 0.10, W * 0.18, W * 0.15, W * 0.15],
            styles=styles,
            alignments=["B", "L", "R", "R", "R", "R", "R"],
        )
    )
    story.append(Paragraph("Tablo 1.1: Kategorik değişkenlerin (Category, Segment, Region, Ship Mode) frekans ve satış özetleri.", styles["CaptionTR"]))

    # =========================================================================
    # BÖLÜM 2: ARAŞTIRMA SORULARI VE HİPOTEZLER
    # =========================================================================
    story.extend(section_heading("2. Araştırma Soruları ve Hipotezler", styles, W))
    story.append(
        Paragraph(
            "Beş zorunlu hipotez testinin her biri için veri setinin iş yapısına uygun bir araştırma sorusu kurulmuştur. "
            "Seçilen testler çift yönlü (T1, T2), tek yönlü sağ kuyruk (T3, T4) ve tek yönlü sol kuyruk (T5) "
            "hipotezlerinin tamamını kapsamaktadır.",
            styles["BodyTR"],
        )
    )

    test_order = ["one_sample_t", "one_prop_z", "two_sample_t", "paired_t", "two_prop_z"]
    hyp_rows: List[List[str]] = []
    for idx, key in enumerate(test_order, start=1):
        res = manual_results[key]
        hyp_rows.append(
            [
                f"T{idx}",
                res["test_name"],
                _short_dir(ALT_LABELS_TR[res["alternative"]]),
                res["research_question"],
                f"H₀: {res['h0']}\nH₁: {res['h1']}",
            ]
        )
    story.append(
        make_styled_table(
            headers=["No", "Hipotez Testi", "Yön", "Araştırma Sorusu", "Hipotezler (H₀ / H₁)"],
            rows=hyp_rows,
            col_widths=[W * 0.05, W * 0.20, W * 0.10, W * 0.31, W * 0.34],
            styles=styles,
            alignments=["C", "B", "C", "L", "L"],
        )
    )
    story.append(Paragraph("Tablo 2.1: 5 zorunlu hipotez testi için araştırma soruları, test yönleri ve H₀ / H₁ ifadeleri.", styles["CaptionTR"]))

    # =========================================================================
    # BÖLÜM 3: YÖNTEMLER VE FORMÜLLER
    # =========================================================================
    story.extend(section_heading("3. Yöntemler ve Formüller", styles, W))
    story.append(
        Paragraph(
            "<b>11 Adımlık Manuel Test Mantığı:</b> <code>src/stats_manual.py</code> modülünde her hipotez testi, ders "
            "yönergesinde tanımlanan 11 adımı sırasıyla ve şeffaf biçimde yürütür. Örneklem istatistikleri "
            "(x̄, s², s, p̂, d̄, s_d, SE, df, t, z) temel aritmetikle manuel hesaplanır; <code>scipy.stats.t</code> ve "
            "<code>scipy.stats.norm</code> yalnızca teorik tablo (PPF/CDF/SF) okuması amacıyla kullanılır:",
            styles["BodyTR"],
        )
    )
    steps_summary_pairs = [
        ("1–3. Hipotez Kurulumu:", "Araştırma sorusunun oluşturulması; sıfır (H₀) ve alternatif (H₁) hipotezlerinin yazılması; testin tek yönlü (sağ/sol kuyruk) veya çift yönlü olduğunun belirlenmesi."),
        ("4–5. Yöntem & Varsayım:", "Uygun testin gerekçesiyle seçilmesi; bağımsızlık, Shapiro-Wilk / Merkezi Limit Teoremi (CLT), Levene varyans homojenliği ve oran normal yaklaşım (np₀ ≥ 10) koşullarının incelenmesi."),
        ("6–9. Hesaplama:", "Anlamlılık düzeylerinin (α ∈ {0.01, 0.05, 0.10}) belirlenmesi; ders formülüyle test istatistiğinin, kritik değerlerin, ret bölgelerinin ve p-değerinin hesaplanması."),
        ("10–11. Karar & Yorum:", "Kritik değer ve p-değeri yöntemleriyle istatistiksel kararın verilmesi, iki yöntemin uyum kontrolü ve sonucun araştırma sorusu kapsamında yorumlanması."),
    ]
    for st_head, st_desc in steps_summary_pairs:
        story.append(Paragraph(f"• <b>{escape(st_head)}</b> {escape(st_desc)}", styles["BulletTR"]))
    story.append(Spacer(1, 3))

    r2t = manual_results["two_sample_t"]["sample_summary"]
    formula_rows = [
        [
            "T1. Tek Örneklem Ortalama t",
            "t = (x̄ − μ₀) / (s / √n)",
            "df = n − 1 (9,799)",
            "σ bilinmiyor; n = 9,800 ≥ 30 (CLT geçerli). Doğrulama: scipy.stats.ttest_1samp.",
        ],
        [
            "T2. Tek Örneklem Oran z",
            "z = (p̂ − p₀) / √[p₀(1 − p₀) / n]",
            "N(0, 1)",
            "H₀ varyansı SE₀ kullanılır (np₀ = 2,450 ≥ 10). Doğrulama: proportions_ztest(prop_var=p0).",
        ],
        [
            "T3. Bağımsız 2 Örneklem Welch t",
            "t = (x̄₁ − x̄₂) / √(s₁²/n₁ + s₂²/n₂)",
            f"Welch df = {manual_results['two_sample_t']['df']:.2f}",
            f"Levene F = {r2t['levene_stat']:.4f}, p = {r2t['levene_p']:.5f} < 0.05 → varyanslar eşit değil (Welch). Doğrulama: ttest_ind(equal_var=False).",
        ],
        [
            "T4. Bağımlı 2 Örneklem t",
            "t = d̄ / (s_d / √n),  dᵢ = x₁ᵢ − x₂ᵢ",
            f"df = n − 1 ({int(manual_results['paired_t']['df'])})",
            f"2017 ve 2018'de ortak {manual_results['paired_t']['sample_summary']['n_pairs']} müşteri eşleştirildi (CLT geçerli). Doğrulama: scipy.stats.ttest_rel.",
        ],
        [
            "T5. İki Örneklem Oran z",
            "z = (p̂₁ − p̂₂) / √[p̂(1−p̂)(1/n₁+1/n₂)]\np̂ = (x₁ + x₂) / (n₁ + n₂)",
            "N(0, 1)",
            "Havuzlanmış oran p̂ altında tüm beklenen hücre frekansları ≥ 10. Doğrulama: proportions_ztest.",
        ],
    ]
    story.append(
        make_styled_table(
            headers=["Test", "Ders Formülü", "Dağılım / df", "Varsayım, Varyans Kabulü ve Kütüphane Doğrulaması"],
            rows=formula_rows,
            col_widths=[W * 0.21, W * 0.27, W * 0.14, W * 0.38],
            styles=styles,
            alignments=["B", "L", "C", "L"],
        )
    )
    story.append(Paragraph("Tablo 3.1: 5 zorunlu hipotez testinin manuel ders formülleri, serbestlik dereceleri ve doğrulama fonksiyonları.", styles["CaptionTR"]))

    # =========================================================================
    # BÖLÜM 4: HESAPLAMA SONUÇLARI VE GRAFİKLER
    # =========================================================================
    story.extend(section_heading("4. Hesaplama Sonuçları ve Grafikler", styles, W))
    story.append(Paragraph("4.1 Nicel Betimsel İstatistikler, Kovaryans ve Korelasyon", styles["SectionH2"]))

    def _fmt_q(var_name: str, v: float) -> str:
        if var_name in ("Order Year", "Order Month", "Ship Days"):
            return f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}"
        return f"{v:,.2f}"

    basic_rows = []
    outlier_rows = []
    for _, r in desc_csv.iterrows():
        vn = str(r["Değişken"])
        basic_rows.append(
            [
                vn,
                f"{int(r['N']):,}",
                f"{float(r['Ortalama']):,.2f}",
                f"{float(r['Medyan (Q2)']):,.2f}",
                f"{float(r['Varyans']):,.2f}",
                f"{float(r['Std. Sapma']):,.2f}",
                f"{float(r['Min']):,.3f}",
                f"{float(r['Max']):,.2f}",
            ]
        )
        outlier_rows.append(
            [
                vn,
                _fmt_q(vn, float(r["Q1 (%25)"])),
                _fmt_q(vn, float(r["Q2 (%50)"])),
                _fmt_q(vn, float(r["Q3 (%75)"])),
                _fmt_q(vn, float(r["IQR"])),
                _fmt_q(vn, float(r["IQR Alt Sınır"])),
                _fmt_q(vn, float(r["IQR Üst Sınır"])),
                f"{int(r['Aykırı Sayısı']):,} (%{float(r['Aykırı Oranı (%)']):.2f})",
                f"{float(r['Çarpıklık (Skew)']):.3f}",
                f"{float(r['Basıklık (Kurt)']):.2f}",
            ]
        )

    story.append(
        make_styled_table(
            headers=["Değişken", "N", "Ortalama", "Medyan", "Varyans", "Std. Sapma", "Min", "Max"],
            rows=basic_rows,
            col_widths=[W * 0.15, W * 0.08, W * 0.13, W * 0.11, W * 0.16, W * 0.13, W * 0.11, W * 0.13],
            styles=styles,
            alignments=["B", "R", "R", "R", "R", "R", "R", "R"],
        )
    )
    story.append(Paragraph("Tablo 4.1a: Nicel değişkenlerin temel betimsel istatistikleri (kaynak: outputs/descriptive_stats.csv).", styles["CaptionTR"]))

    story.append(
        make_styled_table(
            headers=["Değişken", "Q1", "Q2", "Q3", "IQR", "Alt Sınır", "Üst Sınır", "Aykırı Sayı (%)", "Çarpıklık", "Basıklık"],
            rows=outlier_rows,
            col_widths=[W * 0.13, W * 0.08, W * 0.08, W * 0.08, W * 0.08, W * 0.10, W * 0.10, W * 0.15, W * 0.10, W * 0.10],
            styles=styles,
            alignments=["B", "R", "R", "R", "R", "R", "R", "R", "R", "R"],
        )
    )
    story.append(Paragraph("Tablo 4.1b: Çeyrekler (Q1, Q2, Q3), IQR sınırları, aykırı değer sayıları ve dağılım şekil ölçütleri.", styles["CaptionTR"]))

    # Kovaryans ve Korelasyon tabloları tam genişlikte (sayı kırılması olmadan)
    cov_cols = list(cov_csv.columns)
    cov_tbl = make_styled_table(
        headers=["Değişken"] + cov_cols,
        rows=[[str(idx)] + [f"{float(cov_csv.loc[idx, c]):,.4f}" for c in cov_cols] for idx in cov_csv.index],
        col_widths=[W * 0.20] + [W * 0.20] * len(cov_cols),
        styles=styles,
        alignments=["B", "R", "R", "R", "R"],
    )
    story.append(KeepTogether([cov_tbl, Paragraph("Tablo 4.2a: Nicel değişkenler arası örneklem kovaryans matrisi (ddof=1; kaynak: outputs/covariance_matrix.csv).", styles["CaptionTR"])]))

    corr_tbl = make_styled_table(
        headers=["Değişken"] + cov_cols,
        rows=[[str(idx)] + [f"{float(corr_df.loc[idx, c]):.4f}" for c in cov_cols] for idx in corr_df.index],
        col_widths=[W * 0.20] + [W * 0.20] * len(cov_cols),
        styles=styles,
        alignments=["B", "R", "R", "R", "R"],
    )
    story.append(KeepTogether([corr_tbl, Paragraph("Tablo 4.2b: Ek bilgi olarak Pearson korelasyon matrisi.", styles["CaptionTR"])]))

    story.append(
        Paragraph(
            f"<b>Kovaryans ve Pearson Korelasyon Notu:</b> <code>Sales</code> ile <code>Ship Days</code> kovaryansı "
            f"<b>{float(cov_csv.loc['Sales', 'Ship Days']):.4f}</b> (r = <b>{float(corr_df.loc['Sales', 'Ship Days']):.4f}</b>), "
            f"<code>Order Year</code> kovaryansı <b>{float(cov_csv.loc['Sales', 'Order Year']):.4f}</b> "
            f"(r = <b>{float(corr_df.loc['Sales', 'Order Year']):.4f}</b>) ve <code>Order Month</code> kovaryansı "
            f"<b>{float(cov_csv.loc['Sales', 'Order Month']):.4f}</b> (r = <b>{float(corr_df.loc['Sales', 'Order Month']):.4f}</b>) "
            f"olarak hesaplanmıştır. Ölçek etkisinden arındırılmış korelasyonların sıfıra çok yakın olması (|r| &lt; 0.025) "
            f"nicel değişkenler arasında güçlü bir doğrusal ilişki olmadığını doğrulamaktadır.",
            styles["BodyTR"],
        )
    )

    # 4.2 Betimsel Grafikler — 2'li ızgara
    story.append(Paragraph("4.2 Betimsel ve Kategorik Grafikler (2'li Izgara)", styles["SectionH2"]))
    story.append(
        make_image_pair(
            (PLOTS_DIR / "01_sales_hist_boxplot.png", "Şekil 4.1: Sales ($) — Boxplot ve Histogram (sağa çarpık, 1.145 aykırı)."),
            (PLOTS_DIR / "02_sales_log_hist_boxplot.png", "Şekil 4.2: log(1 + Sales) — Log dönüşüm sonrası simetrik dağılım."),
            W,
            6.2 * cm,
            styles,
        )
    )
    story.append(
        make_image_pair(
            (PLOTS_DIR / "03_ship_days_hist_boxplot.png", "Şekil 4.3: Ship Days (Gün) — Boxplot ve Histogram (0 aykırı)."),
            (PLOTS_DIR / "04_categorical_overview.png", "Şekil 4.4: Category, Segment, Region ve Ship Mode dağılımları."),
            W,
            6.4 * cm,
            styles,
        )
    )
    story.append(
        KeepTogether(
            [
                scaled_image(PLOTS_DIR / "05_subcategory_sales.png", max_width=W * 0.90, max_height=6.5 * cm),
                Paragraph("Şekil 4.5: En yüksek toplam satışa sahip ilk 10 alt kategorinin toplam ve ortalama satış özeti.", styles["CaptionTR"]),
            ]
        )
    )

    # 4.3 Alpha Karar Matrisi + Doğrulama Tablosu + 5 Test Özeti
    story.append(Paragraph("4.3 α ∈ {0.01, 0.05, 0.10} Karar Matrisi ve Kütüphane Doğrulaması", styles["SectionH2"]))

    alpha_rows: List[List[str]] = []
    for _, r in alpha_csv.iterrows():
        df_str = str(r["df"])
        if df_str.endswith(".00"):
            df_str = df_str[:-3]
        alpha_rows.append(
            [
                str(r["Test Adı"]),
                _short_dir(str(r["Yön"])),
                str(r["Dağılım"]),
                f"{float(r['Test İstatistiği']):.4f}",
                df_str,
                f"{float(r['p-değeri']):.6f}",
                _short_dec(str(r["α = 0.01"])),
                _short_dec(str(r["α = 0.05"])),
                _short_dec(str(r["α = 0.10"])),
                str(r["α Duyarlılığı"]),
            ]
        )
    story.append(
        make_styled_table(
            headers=["Test Adı", "Yön", "Tip", "Stat", "df", "p-Değeri", "α = 0.01", "α = 0.05", "α = 0.10", "α Etkisi"],
            rows=alpha_rows,
            col_widths=[W * 0.20, W * 0.09, W * 0.045, W * 0.085, W * 0.085, W * 0.10, W * 0.09, W * 0.09, W * 0.09, W * 0.125],
            styles=styles,
            alignments=["B", "C", "C", "R", "R", "R", "C", "C", "C", "C"],
            highlight_decision_cols=[6, 7, 8],
        )
    )
    story.append(Paragraph("Tablo 4.3: 5 zorunlu hipotez testi için α ∈ {0.01, 0.05, 0.10} karar matrisi (outputs/alpha_comparison.csv; Ret Yok = H₀ Reddedilemez).", styles["CaptionTR"]))

    ver_rows: List[List[str]] = []
    for _, r in verify_csv.iterrows():
        ver_rows.append(
            [
                str(r["Test Adı"]),
                f"{float(r['Manuel İstatistik']):.6f}",
                f"{float(r['Kütüphane İstatistik']):.6f}",
                f"{float(r['İstatistik Farkı |Δ|']):.2e}",
                f"{float(r['Manuel p-değeri']):.6f}",
                f"{float(r['Kütüphane p-değeri']):.6f}",
                f"{float(r['p-değeri Farkı |Δ|']):.2e}",
                str(r["Doğrulama"]),
            ]
        )
    story.append(
        make_styled_table(
            headers=["Test Adı", "Manuel Stat", "Kütüp. Stat", "|Δ Stat|", "Manuel p", "Kütüp. p", "|Δ p|", "Durum"],
            rows=ver_rows,
            col_widths=[W * 0.25, W * 0.11, W * 0.11, W * 0.105, W * 0.11, W * 0.11, W * 0.105, W * 0.10],
            styles=styles,
            alignments=["B", "R", "R", "R", "R", "R", "R", "C"],
        )
    )
    story.append(Paragraph("Tablo 4.4: Manuel ders formülü ile scipy / statsmodels çıktılarının doğrulama fark tablosu (outputs/verification_comparison.csv).", styles["CaptionTR"]))

    # 5 testin 11 adımlık temel hesaplama özeti (kompakt tablo)
    detail_rows: List[List[str]] = []
    for idx, key in enumerate(test_order, start=1):
        res = manual_results[key]
        ss = res["sample_summary"]
        at = res["alpha_table"]
        row_05 = at.loc[at["Alpha (α)"] == 0.05].iloc[0]
        if key == "one_sample_t":
            obs_txt = f"n = {ss['n']:,}, x̄ = {ss['mean']:.2f}, s = {ss['std']:.2f}, SE = {ss['se']:.4f}, μ₀ = {ss['mu0']:g}"
        elif key == "one_prop_z":
            obs_txt = f"x = {ss['x']:,}/{ss['n']:,}, p̂ = {ss['p_hat']:.4f}, p₀ = {ss['p0']:.2f}, SE₀ = {ss['se0']:.6f}"
        elif key == "two_sample_t":
            obs_txt = f"Tech: n₁={ss['n1']:,}, x̄₁={ss['mean1']:.2f}; Furn: n₂={ss['n2']:,}, x̄₂={ss['mean2']:.2f}; SE={ss['se']:.2f}"
        elif key == "paired_t":
            obs_txt = f"n = {ss['n_pairs']} çift, 2018={ss['mean_after']:.2f}, 2017={ss['mean_before']:.2f}, d̄=+{ss['mean_diff']:.2f}, SE_d={ss['se_diff']:.2f}"
        else:
            obs_txt = f"Corp: {ss['x1']}/{ss['n1']} ({ss['p1']:.4f}); Cons: {ss['x2']}/{ss['n2']} ({ss['p2']:.4f}); p̂={ss['p_pool']:.4f}"
        detail_rows.append(
            [
                f"T{idx}",
                res["test_name"],
                obs_txt,
                f"{row_05['Ret Bölgesi']}\n(Kritik: {row_05['Kritik Değer']})",
                f"{res['statistic']:.4f}\n(p={res['p_value']:.6f})",
                _short_dec(str(row_05["p-değeri Kararı"])),
            ]
        )
    story.append(
        make_styled_table(
            headers=["No", "Test Adı", "Örneklem Özeti & Standart Hata", "Ret Bölgesi (α=0.05)", "Stat & p", "α=0.05"],
            rows=detail_rows,
            col_widths=[W * 0.05, W * 0.20, W * 0.34, W * 0.19, W * 0.13, W * 0.09],
            styles=styles,
            alignments=["C", "B", "L", "C", "R", "C"],
            highlight_decision_cols=[5],
        )
    )
    story.append(Paragraph("Tablo 4.5: 5 hipotez testi için 11 adımlık akıştan özetlenen örneklem değerleri, α = 0.05 ret bölgeleri ve kararlar.", styles["CaptionTR"]))

    # 5 test x 3 alpha kritik değer ve ret bölgesi ayrıntı tablosu
    crit_detail_rows: List[List[str]] = []
    for idx, key in enumerate(test_order, start=1):
        res = manual_results[key]
        for _, ar in res["alpha_table"].iterrows():
            crit_detail_rows.append(
                [
                    f"T{idx}",
                    res["test_name"],
                    f"{float(ar['Alpha (α)']):.2f}",
                    str(ar["Kritik Değer"]),
                    str(ar["Ret Bölgesi"]),
                    f"{float(ar['Test İstatistiği']):.4f}",
                    f"{float(ar['p-değeri']):.6f}",
                    _short_dec(str(ar["Kritik Değer Kararı"])),
                    _short_dec(str(ar["p-değeri Kararı"])),
                ]
            )
    story.append(
        make_styled_table(
            headers=["No", "Test Adı", "α", "Kritik", "Ret Bölgesi", "Stat", "p-Değeri", "Kritik K.", "p Kararı"],
            rows=crit_detail_rows,
            col_widths=[W * 0.05, W * 0.22, W * 0.06, W * 0.10, W * 0.21, W * 0.09, W * 0.10, W * 0.085, W * 0.085],
            styles=styles,
            alignments=["C", "B", "C", "C", "C", "R", "R", "C", "C"],
            highlight_decision_cols=[7, 8],
        )
    )
    story.append(Paragraph("Tablo 4.6: 5 test için α ∈ {0.01, 0.05, 0.10} kritik değerleri, ret bölgeleri ve kritik/p-değeri karar uyumu.", styles["CaptionTR"]))

    # 4.4 Teorik Dağılım Grafikleri — 2'li ızgara (başlık ilk çiftle birlikte tutulur)
    first_pair = make_image_pair(
        (PLOTS_DIR / "06_test1_one_sample_t.png", "Şekil 4.6: Test 1 — Tek Örneklem Ortalama t-Testi (t = 1.7012, p = 0.088930)."),
        (PLOTS_DIR / "07_test2_one_prop_z.png", "Şekil 4.7: Test 2 — Tek Örneklem Oran z-Testi (z = 2.0296, p = 0.042400)."),
        W,
        6.2 * cm,
        styles,
    )
    story.append(
        KeepTogether(
            [
                Paragraph("4.4 Hipotez Testleri Teorik Dağılım Grafikleri (2'li Izgara, α = 0.05)", styles["SectionH2"]),
                first_pair,
            ]
        )
    )
    story.append(
        make_image_pair(
            (PLOTS_DIR / "08_test3_two_sample_t.png", "Şekil 4.8: Test 3 — Bağımsız 2 Örneklem Welch t-Testi (t = 3.7179, p = 0.000103)."),
            (PLOTS_DIR / "09_test4_paired_t.png", "Şekil 4.9: Test 4 — Bağımlı 2 Örneklem t-Testi (t = 1.6201, p = 0.052892)."),
            W,
            6.2 * cm,
            styles,
        )
    )
    story.append(
        KeepTogether(
            [
                scaled_image(PLOTS_DIR / "10_test5_two_prop_z.png", max_width=W * 0.72, max_height=6.4 * cm),
                Paragraph("Şekil 4.10: Test 5 — İki Örneklem Oran z-Testi (z = -2.7385, p = 0.003086, sol kuyruk ret bölgesi).", styles["CaptionTR"]),
            ]
        )
    )

    # =========================================================================
    # BÖLÜM 5: BULGULARIN YORUMU
    # =========================================================================
    story.extend(section_heading("5. Bulguların Yorumu", styles, W))

    r1t = manual_results["one_sample_t"]
    r1p = manual_results["one_prop_z"]
    r2t_full = manual_results["two_sample_t"]
    rpair = manual_results["paired_t"]
    r2p = manual_results["two_prop_z"]
    ps = rpair["sample_summary"]

    story.append(
        Paragraph(
            f"<b>1) Kütüphane Doğrulama Hassasiyeti (≤ 4.44e-16):</b> Beş testin tamamında ders formülleriyle hesaplanan "
            f"manuel istatistik ve p-değerleri <code>scipy.stats</code> ve <code>statsmodels</code> çıktılarıyla makine "
            f"hassasiyeti düzeyinde eşleşmiştir (en büyük istatistik farkı bağımlı t-testinde <b>{max_stat_diff:.2e}</b>, "
            f"tek örneklem t-testinde <b>2.22e-16</b>, diğer üç testte <b>0.00e+00</b>; en büyük p-değeri farkı "
            f"<b>{max_p_diff:.2e}</b>). Tek örneklem oran z-testinde <code>prop_var=p0</code> ve bağımsız iki örneklem "
            f"t-testinde Levene testi (p = {r2t_full['sample_summary']['levene_p']:.5f}) sonucu <code>equal_var=False</code> "
            f"seçilmesi ders formülleriyle tam örtüşmeyi sağlamıştır.",
            styles["BodyTR"],
        )
    )
    story.append(
        Paragraph(
            f"<b>2) Anlamlılık Düzeyi (α ∈ {{0.01, 0.05, 0.10}}) Değişiminin Kararlara Etkisi:</b> α küçüldükçe "
            f"(0.10 → 0.05 → 0.01) I. Tip Hata toleransı azalır, kritik değer mutlakça büyür ve H₀'ı reddetmek zorlaşır. "
            f"Beş testten <b>{alpha_sensitive_count}</b> tanesi α değişimine duyarlıdır: <b>T1</b> "
            f"(t = {r1t['statistic']:.4f}, p = {r1t['p_value']:.6f}) ve <b>T4</b> (t = {rpair['statistic']:.4f}, "
            f"p = {rpair['p_value']:.6f}) yalnızca α = 0.10'da H₀'ı reddederken; <b>T2</b> (z = {r1p['statistic']:.4f}, "
            f"p = {r1p['p_value']:.6f}) α = 0.05 ve α = 0.10'da H₀'ı reddedip α = 0.01'de reddedememektedir. Buna "
            f"karşılık <b>T3</b> (p = {r2t_full['p_value']:.6f}) ve <b>T5</b> (p = {r2p['p_value']:.6f}) her üç "
            f"anlamlılık düzeyinde de H₀'ı güçlü biçimde reddetmektedir.",
            styles["BodyTR"],
        )
    )
    story.append(
        make_callout(
            f"<b>Bağımlı t-Testi Sınır Etkisi (n = {ps['n_pairs']}, p = {rpair['p_value']:.6f} ≈ 0.0529):</b> "
            f"2017 ve 2018 yıllarında ortak alışveriş yapan aynı <b>n = {ps['n_pairs']}</b> müşterinin yıllık toplam "
            f"harcama ortalaması ${ps['mean_before']:,.2f}'dan ${ps['mean_after']:,.2f}'a yükselmiştir "
            f"(d̄ = +${ps['mean_diff']:,.2f}, s_d = ${ps['std_diff']:,.2f}, t = {rpair['statistic']:.4f}, df = {int(rpair['df'])}). "
            f"Tek yönlü p-değeri 0.05 eşiğinin yalnızca 0.0029 üzerinde kaldığından α = 0.05'te (t_kr = 1.6476) H₀ "
            f"reddedilemezken α = 0.10'da (t_kr = 1.2831) H₀ reddedilmektedir. Bu sınır vakası, karar verirken yalnızca "
            f"tek bir α eşiğine değil tam p-değerine, etki büyüklüğüne ve çoklu α tablosuna bakılmasının önemini vurgular.",
            styles,
            W,
            bg=CALLOUT_BG,
            border=NAVY,
        )
    )
    story.append(Spacer(1, 3))
    story.append(
        Paragraph(
            f"<b>İş Yorumu:</b> Technology kategorisi ortalama satışta Furniture'dan +${r2t_full['sample_summary']['diff']:.2f} "
            f"daha yüksek olup (p = {r2t_full['p_value']:.6f}) ciro yoğunluğunu belirlemektedir. Corporate segmentinde "
            f"≤ 2 gün hızlı teslimat oranının Consumer segmentinden %{abs(r2p['sample_summary']['diff'])*100:.2f} puan "
            f"düşük çıkması (p = {r2p['p_value']:.6f}) kurumsal lojistik süreçlerinde teslimat hızı iyileştirme alanı "
            f"olduğunu göstermektedir.",
            styles["BodyTR"],
        )
    )

    # =========================================================================
    # BÖLÜM 6: KAYNAKÇA VE DEPO BİLGİLERİ
    # =========================================================================
    story.extend(section_heading("6. Kaynakça ve Depo Bilgileri", styles, W))
    refs = [
        f"<b>Veri Seti (Kaggle):</b> Rohit Sahoo, <i>Sales Forecasting — Superstore Sales Dataset (train.csv)</i>, {KAGGLE_URL}",
        "<b>Ders Kaynağı:</b> Yıldız Teknik Üniversitesi, <i>BLM2011 İstatistik ve Olasılık Hesapları Dersi</i> — Ders Notları ve Proje Ödevi Yönergesi (Aralık 2026).",
        "<b>Resmi Python Kütüphane Kaynakları:</b> pandas (https://pandas.pydata.org), NumPy (https://numpy.org), "
        "SciPy <code>scipy.stats</code> (https://docs.scipy.org/doc/scipy/reference/stats.html), "
        "Statsmodels (https://www.statsmodels.org), Matplotlib (https://matplotlib.org), "
        "Seaborn (https://seaborn.pydata.org), Streamlit (https://docs.streamlit.io), "
        "ReportLab (https://docs.reportlab.com).",
    ]
    for ref in refs:
        story.append(Paragraph(f"• {ref}", styles["BulletTR"]))

    story.append(
        Paragraph(
            "<b>Streamlit Arayüzü ve README Kullanım Notu:</b> Proje dizinindeki <code>README.md</code> dosyasında "
            "kurulum (<code>pip install -r requirements.txt</code>), komut satırı doğrulama adımları "
            "(<code>python -m src.preprocess</code>, <code>python -m src.stats_manual</code>, "
            "<code>python -m src.stats_verify</code>, <code>python -m src.plots</code>) ve arayüz çalıştırma "
            "talimatları yer almaktadır. <code>streamlit run app.py</code> ile başlatılan arayüz 4 sekmeden oluşur: "
            "<b>Veri &amp; Betimsel</b>, <b>Test Seçimi</b> (varsayılan 5 test + özel parametre girişi ve 11 adımlık "
            "rapor), <b>Alpha Karşılaştırma</b> ve <b>Grafikler</b> (PNG dışa aktarım destekli).",
            styles["BodyTR"],
        )
    )

    # =========================================================================
    # BÖLÜM 7: KATKI DAĞILIMI VE ARAÇ KULLANIMI
    # =========================================================================
    story.extend(section_heading("7. Katkı Dağılımı ve Araç Kullanımı", styles, W))

    contrib_rows = [
        [
            "Sema Almasri\n(26011603)",
            "Veri Ön İşleme, Manuel İstatistik Motoru ve Arayüz",
            "src/preprocess.py, src/stats_manual.py, app.py, data/train.csv",
            "Göreli veri yükleme ve ön işleme, 5 testin 11 adımlık ders formülü kodlaması, 4 sekmeli Streamlit arayüzü ve özel parametre test akışı.",
        ],
        [
            "Betül Temiz\n(24011043)",
            "Kütüphane Doğrulaması, Görselleştirme, Raporlama ve Dokümantasyon",
            "src/stats_verify.py, src/plots.py, README.md, rapor/build_report.py",
            "scipy/statsmodels doğrulama fark tabloları, 10 PNG grafik üretimi ve çakışma giderme, α karşılaştırma yorumları, README ve ReportLab PDF raporu.",
        ],
        [
            "Ortak Çalışma",
            "Araştırma Soruları, Varsayım Kontrolü ve Son Doğrulama",
            "outputs/*.csv, outputs/plots/*.png,\nBLM2011_Proje_Raporu.pdf",
            "5 araştırma sorusu ve H₀/H₁ tasarımı, Levene/CLT varsayım değerlendirmesi, CSV–arayüz–PDF çapraz doğrulaması ve sunum hazırlığı.",
        ],
    ]
    story.append(
        make_styled_table(
            headers=["Öğrenci / Rol", "Sorumluluk Alanı", "İlgili Dosyalar", "Gerçekleştirilen Katkılar"],
            rows=contrib_rows,
            col_widths=[W * 0.16, W * 0.21, W * 0.25, W * 0.38],
            styles=styles,
            alignments=["B", "L", "L", "L"],
        )
    )
    story.append(Paragraph("Tablo 7.1: Grup üyeleri arasında proje iş bölümü ve teknik katkı dağılımı.", styles["CaptionTR"]))

    story.append(
        Paragraph(
            "<b>Yapay Zeka Destekli Geliştirme ve Kontrol Notu:</b> Kod yapısının modülerleştirilmesi, Streamlit arayüz "
            "stillerinin koyu tema uyumluluğu, grafik etiket yerleşimlerinin optimize edilmesi ve ReportLab PDF şablonunun "
            "hazırlanmasında yapay zeka destekli geliştirme araçlarından destek alınmıştır. Tüm formüller, parametre "
            "ayarları (<code>dayfirst=True</code>, Welch df, <code>prop_var=p0</code>), istatistiksel kararlar ve rapor "
            "değerleri grup üyeleri tarafından <code>scipy</code>/<code>statsmodels</code> doğrulaması, Streamlit "
            "<code>AppTest</code> ve CSV–PDF çapraz kontrolleriyle doğrulanmıştır.",
            styles["BodyTR"],
        )
    )

    doc.build(story, onFirstPage=add_page_chrome, onLaterPages=add_page_chrome)
    return output_pdf


if __name__ == "__main__":
    out_path = build_report()
    print(f"PDF rapor üretildi: {out_path} ({out_path.stat().st_size:,} bayt)")
