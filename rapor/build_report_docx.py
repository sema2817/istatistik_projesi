"""BLM2011 İstatistik ve Olasılık Hesapları — Düzenlenebilir Word (.docx) Rapor Üreticisi.

Tüm istatistiksel değerleri doğrudan outputs/*.csv dosyalarından, outputs/plots/*.png
görsellerinden ve src/ modüllerinden okuyarak sade, doğal bir öğrenci Word raporu üretir.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image as PILImage

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import VARIABLE_TYPES, detect_iqr_outliers, get_full_descriptive_bundle
from scipy.stats import t as t_dist

from src.plots import paired_difference_frame
from src.stats_manual import (
    ALPHA_LEVELS,
    ALT_LABELS_TR,
    ERROR_MEANINGS,
    build_unit_check,
    format_df,
    one_row_per_order,
    paired_coverage,
    run_all_default_tests,
)
from src.stats_verify import verify_all_tests

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORT_DIR = PROJECT_ROOT / "rapor"
DOCX_OUTPUT_PATH = REPORT_DIR / "BLM2011_Proje_Raporu.docx"

KAGGLE_URL = "https://www.kaggle.com/datasets/rohitsahoo/sales-forecasting"
GITHUB_URL = "https://github.com/sema2817/istatistik_projesi"
AUTHORS_LINE = "Sema Almasri (26011603)  |  Betül Temiz (24011043)"

# Sade, göz yormayan akademik Word renk paleti
FONT_NAME = "Calibri"
FONT_MONO = "Consolas"  # Sıfırı çizgilidir; "p0" bu yüzden metinde düz yazı tipiyle basılır
C_HEADING1 = RGBColor(0x1F, 0x4E, 0x79)   # Klasik Word akademik mavi
C_HEADING2 = RGBColor(0x2F, 0x55, 0x97)
C_BODY = RGBColor(0x1F, 0x29, 0x37)       # Yumuşak koyu gri
C_MUTED = RGBColor(0x5A, 0x65, 0x77)
C_TBL_HDR_TXT = RGBColor(0x1F, 0x38, 0x64)
C_REJECT_TXT = RGBColor(0x99, 0x1B, 0x1B)
C_FAIL_TXT = RGBColor(0x16, 0x65, 0x34)

HEX_TBL_HDR_BG = "E8EEF5"    # Sade açık buz mavisi tablo başlığı
HEX_ZEBRA_BG = "F9FAFB"      # Çok hafif zebra satırı
HEX_BORDER = "CBD5E1"        # İnce nötr kenarlık
HEX_HDR_BOTTOM = "8FA8C8"    # Başlık altı ince vurgu çizgisi
HEX_REJECT_BG = "FDECEC"     # Yumuşak pastel kırmızı (H0 Red)
HEX_FAIL_BG = "EDF7ED"       # Yumuşak pastel yeşil (Ret Yok)
HEX_NOTE_BG = "F4F7FB"       # Çok sade vurgu notu arka planı
HEX_NOTE_BORDER = "3B6EA5"

PAGE_CONTENT_WIDTH_CM = 16.6  # A4 (21.0 cm) - 2 * 2.2 cm kenar boşluğu

# Alt/üst simge olarak gerçek Word run'larına çevrilecek matematiksel belirteçler
_SUB_SUPER_PATTERN = re.compile(
    r"(H₀|Hₐ|μ₀|μ₁|μ₂|μ_d,0|μ_d|t_α/2,n−1|t_α,n−1|t_α,df|z_α/2|z_α|σ_p̂|x̄_d|p_c|q₀|x_i,sonra|x_i,önce|p₀|p₁|p₂|n₁|n₂|s₁²|s₂²|s²|s₁|s₂|s_d|SE₀|SE_d|x̄₁|x̄₂|p̂₁|p̂₂|x₁ᵢ|x₂ᵢ|x₁|x₂|dᵢ|t_kr|z_kr)"
)

_SUB_SUPER_MAP: Dict[str, List[Tuple[str, str]]] = {
    "H₀": [("H", "norm"), ("0", "sub")],
    "Hₐ": [("H", "norm"), ("a", "sub")],
    "μ_d,0": [("μ", "norm"), ("d,0", "sub")],
    "t_α/2,n−1": [("t", "norm"), ("α/2, n−1", "sub")],
    "t_α,n−1": [("t", "norm"), ("α, n−1", "sub")],
    "t_α,df": [("t", "norm"), ("α, df", "sub")],
    "z_α/2": [("z", "norm"), ("α/2", "sub")],
    "z_α": [("z", "norm"), ("α", "sub")],
    "σ_p̂": [("σ", "norm"), ("p̂", "sub")],
    "x̄_d": [("x̄", "norm"), ("d", "sub")],
    "p_c": [("p", "norm"), ("c", "sub")],
    "q₀": [("q", "norm"), ("0", "sub")],
    "x_i,sonra": [("x", "norm"), ("i,sonra", "sub")],
    "x_i,önce": [("x", "norm"), ("i,önce", "sub")],
    "μ₀": [("μ", "norm"), ("0", "sub")],
    "μ₁": [("μ", "norm"), ("1", "sub")],
    "μ₂": [("μ", "norm"), ("2", "sub")],
    "μ_d": [("μ", "norm"), ("d", "sub")],
    "p₀": [("p", "norm"), ("0", "sub")],
    "p₁": [("p", "norm"), ("1", "sub")],
    "p₂": [("p", "norm"), ("2", "sub")],
    "n₁": [("n", "norm"), ("1", "sub")],
    "n₂": [("n", "norm"), ("2", "sub")],
    "s₁²": [("s", "norm"), ("1", "sub"), ("²", "norm")],
    "s₂²": [("s", "norm"), ("2", "sub"), ("²", "norm")],
    "s²": [("s²", "norm")],
    "s₁": [("s", "norm"), ("1", "sub")],
    "s₂": [("s", "norm"), ("2", "sub")],
    "s_d": [("s", "norm"), ("d", "sub")],
    "SE₀": [("SE", "norm"), ("0", "sub")],
    "SE_d": [("SE", "norm"), ("d", "sub")],
    "x̄₁": [("x̄", "norm"), ("1", "sub")],
    "x̄₂": [("x̄", "norm"), ("2", "sub")],
    "p̂₁": [("p̂", "norm"), ("1", "sub")],
    "p̂₂": [("p̂", "norm"), ("2", "sub")],
    "x₁ᵢ": [("x", "norm"), ("1i", "sub")],
    "x₂ᵢ": [("x", "norm"), ("2i", "sub")],
    "x₁": [("x", "norm"), ("1", "sub")],
    "x₂": [("x", "norm"), ("2", "sub")],
    "dᵢ": [("d", "norm"), ("i", "sub")],
    "t_kr": [("t", "norm"), ("kr", "sub")],
    "z_kr": [("z", "norm"), ("kr", "sub")],
}

_INLINE_TOKEN_PATTERN = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")


def _set_run_font(
    run: Any,
    name: str = FONT_NAME,
    size_pt: float = 10.5,
    bold: bool = False,
    italic: bool = False,
    color: Optional[RGBColor] = C_BODY,
) -> None:
    run.font.name = name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), name)
    rFonts.set(qn("w:hAnsi"), name)
    rFonts.set(qn("w:cs"), name)
    rFonts.set(qn("w:eastAsia"), name)


def add_formatted_text(
    paragraph: Any,
    text: str,
    size_pt: float = 10.5,
    bold: bool = False,
    italic: bool = False,
    color: Optional[RGBColor] = C_BODY,
) -> None:
    """Metni **kalın**, `kod` ve gerçek Word alt/üst simgeleriyle paragrafa ekler."""
    for part in _INLINE_TOKEN_PATTERN.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            _add_math_runs(paragraph, part[2:-2], size_pt=size_pt, bold=True, italic=italic, color=color)
        elif part.startswith("`") and part.endswith("`"):
            r = paragraph.add_run(part[1:-1])
            _set_run_font(r, name=FONT_MONO, size_pt=max(size_pt - 1.0, 8.0), bold=bold, italic=False, color=C_HEADING1)
        else:
            _add_math_runs(paragraph, part, size_pt=size_pt, bold=bold, italic=italic, color=color)


def _add_math_runs(
    paragraph: Any,
    chunk: str,
    size_pt: float,
    bold: bool,
    italic: bool,
    color: Optional[RGBColor],
) -> None:
    for seg in _SUB_SUPER_PATTERN.split(chunk):
        if not seg:
            continue
        if seg in _SUB_SUPER_MAP:
            for txt, kind in _SUB_SUPER_MAP[seg]:
                r = paragraph.add_run(txt)
                _set_run_font(r, name=FONT_NAME, size_pt=size_pt, bold=bold, italic=italic, color=color)
                if kind == "sub":
                    r.font.subscript = True
                elif kind == "sup":
                    r.font.superscript = True
        else:
            r = paragraph.add_run(seg)
            _set_run_font(r, name=FONT_NAME, size_pt=size_pt, bold=bold, italic=italic, color=color)


def _set_paragraph_bottom_border(paragraph: Any, color_hex: str = "C5D3E0", sz: str = "6") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), sz)
    bottom.set(qn("w:space"), "3")
    bottom.set(qn("w:color"), color_hex)
    pBdr.append(bottom)
    pPr.append(pBdr)


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_margins(cell: Any, top: int = 65, bottom: int = 65, left: int = 90, right: int = 90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_cell_width_cm(cell: Any, width_cm: float) -> None:
    dxa = int(round(width_cm * 566.929))
    tcPr = cell._tc.get_or_add_tcPr()
    for existing in tcPr.findall(qn("w:tcW")):
        tcPr.remove(existing)
    tcW = OxmlElement("w:tcW")
    tcW.set(qn("w:w"), str(dxa))
    tcW.set(qn("w:type"), "dxa")
    tcPr.append(tcW)


def _set_table_borders(
    table: Any,
    border_hex: str = HEX_BORDER,
    hdr_bottom_hex: str = HEX_HDR_BOTTOM,
) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{hdr_bottom_hex}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _set_table_fixed_layout(table: Any, total_width_cm: float) -> None:
    tblPr = table._tbl.tblPr
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(int(round(total_width_cm * 566.929))))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)
    tblLayout = OxmlElement("w:tblLayout")
    tblLayout.set(qn("w:type"), "fixed")
    tblPr.append(tblLayout)


def _set_row_cant_split(row: Any) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def _set_row_header(row: Any) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def _add_page_number_field(paragraph: Any) -> None:
    """Word'ün yerel PAGE / NUMPAGES alanlarını alt bilgiye ekler."""
    for label, field_code in [("Sayfa ", "PAGE"), (" / ", "NUMPAGES")]:
        r_lbl = paragraph.add_run(label)
        _set_run_font(r_lbl, size_pt=8.5, color=C_MUTED)
        r_fld = paragraph.add_run()
        _set_run_font(r_fld, size_pt=8.5, color=C_MUTED)
        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = f" {field_code} "
        fld_sep = OxmlElement("w:fldChar")
        fld_sep.set(qn("w:fldCharType"), "separate")
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")
        r_fld._r.append(fld_begin)
        r_fld._r.append(instr)
        r_fld._r.append(fld_sep)
        r_fld._r.append(fld_end)


def configure_document(doc: Document) -> None:
    """Sayfa boyutunu (A4), kenar boşluklarını, temel stilleri ve üst/alt bilgiyi ayarlar."""
    doc.core_properties.title = "BLM2011 İstatistik ve Olasılık Hesapları — Hipotez Testleri Projesi Raporu"
    doc.core_properties.author = "Sema Almasri (26011603), Betül Temiz (24011043)"
    doc.core_properties.subject = "BLM2011 Hipotez Testleri Projesi"

    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.different_first_page_header_footer = True

    # Normal stil
    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = C_BODY
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(5)

    # Üst bilgi (Sayfa 2+)
    hdr_p = section.header.paragraphs[0]
    hdr_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    hdr_p.paragraph_format.space_after = Pt(2)
    r_hdr = hdr_p.add_run("BLM2011 İstatistik ve Olasılık Hesapları — Hipotez Testleri Projesi")
    _set_run_font(r_hdr, size_pt=8.5, italic=True, color=C_MUTED)
    _set_paragraph_bottom_border(hdr_p, color_hex="D8E0EA", sz="4")

    # Alt bilgi (Sayfa 2+): sol tarafta yazarlar, sağ tarafta Sayfa X / Y
    ftr = section.footer
    ftr_p = ftr.paragraphs[0]
    ftr_p.paragraph_format.space_before = Pt(3)
    ftr_p.paragraph_format.space_after = Pt(0)
    pPr = ftr_p._p.get_or_add_pPr()
    tabs = OxmlElement("w:tabs")
    tab = OxmlElement("w:tab")
    tab.set(qn("w:val"), "right")
    tab.set(qn("w:pos"), str(int(round(PAGE_CONTENT_WIDTH_CM * 566.929))))
    tabs.append(tab)
    pPr.append(tabs)
    r_aut = ftr_p.add_run(AUTHORS_LINE + "\t")
    _set_run_font(r_aut, size_pt=8.5, color=C_MUTED)
    _add_page_number_field(ftr_p)


def add_h1(doc: Document, title: str) -> Any:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.15
    add_formatted_text(p, title, size_pt=13.5, bold=True, color=C_HEADING1)
    _set_paragraph_bottom_border(p, color_hex="C5D3E0", sz="6")
    return p


def add_h2(doc: Document, title: str) -> Any:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.15
    add_formatted_text(p, title, size_pt=11.2, bold=True, color=C_HEADING2)
    return p


def _test_label(name: str) -> str:
    """Tabloda satırı "t-Testi" önünde böler; tirede bölünürse PDF metninde tire bozuk karaktere dönüşür."""
    return re.sub(r" (?=[tz]-Testi)", "\n", name)


def add_body(doc: Document, text: str, space_after: float = 5.5, keep_with_next: bool = False) -> Any:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.keep_with_next = keep_with_next
    add_formatted_text(p, text, size_pt=10.5, color=C_BODY)
    return p


def add_bullet(doc: Document, text: str) -> Any:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(0.65)
    p.paragraph_format.first_line_indent = Cm(-0.35)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3.5)
    r_dot = p.add_run("•\t")
    _set_run_font(r_dot, size_pt=10.0, bold=True, color=C_HEADING2)
    add_formatted_text(p, text, size_pt=10.0, color=C_BODY)
    return p


def add_step(doc: Document, no: int, text: str) -> Any:
    """Ek A için numaralı, asılı girintili kısa adım maddesi ekler."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.left_indent = Cm(0.75)
    p.paragraph_format.first_line_indent = Cm(-0.75)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(0.75))
    p.paragraph_format.line_spacing = 1.08
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    r_no = p.add_run(f"{no}.\t")
    _set_run_font(r_no, size_pt=9.8, bold=True, color=C_HEADING2)
    add_formatted_text(p, text, size_pt=9.8, color=C_BODY)
    return p


def add_soft_note(doc: Document, text: str) -> None:
    """Ağır kutular yerine ince sol kenarlıklı sade not paragrafı ekler."""
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_fixed_layout(tbl, PAGE_CONTENT_WIDTH_CM)
    cell = tbl.cell(0, 0)
    _set_cell_width_cm(cell, PAGE_CONTENT_WIDTH_CM)
    _set_cell_shading(cell, HEX_NOTE_BG)
    _set_cell_margins(cell, top=90, bottom=90, left=140, right=120)
    _set_row_cant_split(tbl.rows[0])

    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="none"/><w:bottom w:val="none"/><w:right w:val="none"/>'
        f'<w:left w:val="single" w:sz="18" w:space="0" w:color="{HEX_NOTE_BORDER}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)

    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    add_formatted_text(p, text, size_pt=9.8, color=C_BODY)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_table_caption(doc: Document, text: str) -> Any:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    add_formatted_text(p, text, size_pt=9.2, italic=True, color=C_MUTED)
    return p


def add_academic_table(
    doc: Document,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths_cm: Sequence[float],
    alignments: Optional[Sequence[str]] = None,
    highlight_decision_cols: Optional[Sequence[int]] = None,
    font_size_pt: float = 8.6,
    caption_above: Optional[str] = None,
    keep_together: bool = True,
    valign: Any = WD_ALIGN_VERTICAL.CENTER,
) -> Any:
    """Sade başlıklı, ince kenarlıklı Word tablosu.

    Satırlar bölünmez (cantSplit), başlık satırı yeni sayfada tekrarlanır (tblHeader).
    keep_together=True iken tablo tek sayfada tutulur; tek satırın sonraki sayfaya taşması önlenir.
    """
    if caption_above:
        add_table_caption(doc, caption_above)

    align_map = {
        "L": WD_ALIGN_PARAGRAPH.LEFT,
        "C": WD_ALIGN_PARAGRAPH.CENTER,
        "R": WD_ALIGN_PARAGRAPH.RIGHT,
        "B": WD_ALIGN_PARAGRAPH.LEFT,
    }
    col_aligns = alignments or ["L"] * len(headers)
    total_w = sum(col_widths_cm)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_fixed_layout(tbl, total_w)
    _set_table_borders(tbl)

    # Başlık satırı
    hdr_row = tbl.rows[0]
    _set_row_header(hdr_row)
    _set_row_cant_split(hdr_row)
    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        _set_cell_width_cm(cell, col_widths_cm[c_idx])
        _set_cell_shading(cell, HEX_TBL_HDR_BG)
        _set_cell_margins(cell, top=65, bottom=65, left=65, right=65)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.08
        add_formatted_text(p, str(h_text), size_pt=font_size_pt, bold=True, color=C_TBL_HDR_TXT)

    # Veri satırları
    for r_idx, row_vals in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        _set_row_cant_split(row)
        is_zebra = (r_idx % 2 == 1)
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            _set_cell_width_cm(cell, col_widths_cm[c_idx])
            _set_cell_margins(cell, top=52, bottom=52, left=65, right=65)
            cell.vertical_alignment = valign

            sval = str(val)
            txt_color = C_BODY
            is_bold = col_aligns[c_idx] == "B"
            if highlight_decision_cols and c_idx in highlight_decision_cols:
                if "Ret Yok" in sval or "Reddedilemez" in sval:
                    _set_cell_shading(cell, HEX_FAIL_BG)
                    txt_color = C_FAIL_TXT
                    is_bold = True
                elif "H₀ Red" in sval:
                    _set_cell_shading(cell, HEX_REJECT_BG)
                    txt_color = C_REJECT_TXT
                    is_bold = True
                elif is_zebra:
                    _set_cell_shading(cell, HEX_ZEBRA_BG)
            elif is_zebra:
                _set_cell_shading(cell, HEX_ZEBRA_BG)

            p = cell.paragraphs[0]
            p.alignment = align_map.get(col_aligns[c_idx], WD_ALIGN_PARAGRAPH.LEFT)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08

            lines = sval.split("\n")
            for li, line in enumerate(lines):
                if li > 0:
                    p.add_run("\n")
                add_formatted_text(p, line, size_pt=font_size_pt, bold=is_bold, color=txt_color)

    if keep_together:
        for row in tbl.rows[:-1]:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    return tbl


def add_figure(
    doc: Document,
    img_path: Path,
    caption: str,
    max_width_cm: float = 15.0,
    max_height_cm: float = 9.2,
) -> None:
    """PNG grafiği en-boy oranını koruyarak ortalı biçimde ve altyazısıyla birleşik ekler."""
    if not img_path.exists():
        raise FileNotFoundError(f"Grafik bulunamadı: {img_path}")
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    ratio = float(ih) / float(iw)
    width_cm = max_width_cm
    height_cm = width_cm * ratio
    if height_cm > max_height_cm:
        height_cm = max_height_cm
        width_cm = height_cm / ratio

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(4)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(10)
    p_cap.paragraph_format.keep_together = True
    add_formatted_text(p_cap, caption, size_pt=9.0, italic=True, color=C_MUTED)


def load_all_project_data() -> Dict[str, Any]:
    """Tüm CSV çıktılarını ve src/ modül sonuçlarını okur; aralarındaki uyumu doğrular."""
    desc_csv = pd.read_csv(OUTPUTS_DIR / "descriptive_stats.csv")
    cov_csv = pd.read_csv(OUTPUTS_DIR / "covariance_matrix.csv", index_col=0)
    alpha_csv = pd.read_csv(OUTPUTS_DIR / "alpha_comparison.csv")
    verify_csv = pd.read_csv(OUTPUTS_DIR / "verification_comparison.csv")
    unit_csv = pd.read_csv(OUTPUTS_DIR / "unit_check.csv")
    paired_csv = pd.read_csv(OUTPUTS_DIR / "paired_descriptive_stats.csv")

    bundle = get_full_descriptive_bundle()
    manual_results = run_all_default_tests(bundle["df"], alpha=0.05)
    live_verify = verify_all_tests(manual_results)

    # CSV ile canlı hesaplamaların birebir eşleştiğini doğrula
    for idx, row in verify_csv.iterrows():
        live_row = live_verify.iloc[idx]
        assert abs(float(row["Manuel İstatistik"]) - float(live_row["Manuel İstatistik"])) < 1e-12
        assert abs(float(row["Manuel p-değeri"]) - float(live_row["Manuel p-değeri"])) < 1e-12

    live_unit = build_unit_check(bundle["df"], manual_results)
    assert (unit_csv["Test İstatistiği"] - live_unit["Test İstatistiği"]).abs().max() < 1e-9
    assert (unit_csv["p-değeri"] - live_unit["p-değeri"]).abs().max() < 1e-9

    # Rapor metnindeki α yorumlarının dayandığı kararlar
    for no, expected in enumerate(("0.10", "0.05 0.10", "0.01 0.05 0.10", "0.10", "0.05 0.10")):
        rejected = " ".join(a for a in ("0.01", "0.05", "0.10") if alpha_csv.loc[no, f"α = {a}"] == "H₀ Red")
        assert rejected == expected, f"T{no + 1} kararları değişti; rapor metni güncellenmeli!"

    # Özellikle Tablo 4.3 (alpha_comparison.csv) T1 ve T4 için α=0.05 kararını kontrol et
    assert alpha_csv.loc[0, "α = 0.05"] == "H₀ Reddedilemez", "T1 α=0.05 beklendiği gibi değil!"
    assert alpha_csv.loc[3, "α = 0.05"] == "H₀ Reddedilemez", "T4 α=0.05 beklendiği gibi değil!"

    return {
        "desc_csv": desc_csv,
        "cov_csv": cov_csv,
        "alpha_csv": alpha_csv,
        "verify_csv": verify_csv,
        "unit_csv": unit_csv,
        "paired_csv": paired_csv,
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


def _fmt_q(var_name: str, v: float) -> str:
    if var_name in ("Order Year", "Order Month", "Ship Days"):
        return f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}"
    return f"{v:,.2f}"


def _shape(values: Any) -> Tuple[float, int]:
    """Ders notlarındaki dağılım ölçütleri: çarpıklık ve IQR yöntemiyle aykırı gözlem sayısı."""
    s = pd.Series(values)
    return float(s.skew()), int(detect_iqr_outliers(s)["Toplam Aykırı Sayısı"])


def _expected_counts(s: Dict[str, Any]) -> str:
    """T5 normal yaklaşım koşulundaki dört beklenen sayıyı yazar (ders notu kuralı: hepsi ≥ 5)."""
    pc = s["p_pool"]
    vals = [s["n1"] * pc, s["n2"] * pc, s["n1"] * (1 - pc), s["n2"] * (1 - pc)]
    assert min(vals) >= 5, "Normal yaklaşım koşulu sağlanmıyor!"
    return ", ".join(f"{n} = {v:,.1f}" for n, v in zip(("n₁p_c", "n₂p_c", "n₁(1 − p_c)", "n₂(1 − p_c)"), vals))


def add_appendix_steps(doc: Document, results: Dict[str, Dict[str, Any]]) -> None:
    """Ek A: T1–T5 için yönergedeki 11 adımı, raporla aynı yuvarlamayla kısa maddeler hâlinde yazar."""
    r1, r2, r3, r4, r5 = (results[k] for k in ("one_sample_t", "one_prop_z", "two_sample_t", "paired_t", "two_prop_z"))
    s1, s2, s3, s4, s5 = (r["sample_summary"] for r in (r1, r2, r3, r4, r5))
    sales = pd.Series(r1["raw_inputs"]["sample"])
    skew1, out1 = _shape(sales)
    skew_log = float(sales.map(math.log1p).skew())
    (skew3a, out3a), (skew3b, out3b) = _shape(r3["raw_inputs"]["sample1"]), _shape(r3["raw_inputs"]["sample2"])
    skew4, out4 = _shape(r4["raw_inputs"]["sample1"] - r4["raw_inputs"]["sample2"])
    cells5 = _expected_counts(s5)
    v3a, v3b = s3["std1"] ** 2 / s3["n1"], s3["std2"] ** 2 / s3["n2"]

    def rows(res: Dict[str, Any]) -> List[Any]:
        return [r for _, r in res["alpha_table"].sort_values("Alpha (α)").iterrows()]

    def regions(res: Dict[str, Any]) -> str:
        def region(r: Any) -> str:
            # Çift yönlü bölgeyi |t| > c biçiminde kısaltır (Kritik Değer sütunu "±c")
            crit = str(r["Kritik Değer"])
            return f"|{res['distribution']}| > {crit[1:]}" if crit.startswith("±") else str(r["Ret Bölgesi"])

        return "; ".join(f"α = {float(r['Alpha (α)']):.2f} için {region(r)}" for r in rows(res)) + "."

    def decisions(res: Dict[str, Any]) -> str:
        parts = []
        for r in rows(res):
            crit, pval = _short_dec(str(r["Kritik Değer Kararı"])), _short_dec(str(r["p-değeri Kararı"]))
            assert crit == pval, "Kritik değer ve p-değeri kararları uyuşmuyor!"
            parts.append(f"α = {float(r['Alpha (α)']):.2f}: {crit}")
        return "Kritik değer ve p-değeri yöntemleri aynı kararı verir. " + "; ".join(parts) + "."

    alpha_txt = "Birincil düzey α = 0.05; karşılaştırma düzeyleri α ∈ {0.01, 0.05, 0.10}."
    tests = [
        ("A.1 T1: Tek Örneklem Ortalama t-Testi", r1, [
            "H₀: μ = 220; Hₐ: μ ≠ 220.",
            "Çift yönlü.",
            "Tek bir nicel değişkenin ortalaması sabit bir değerle karşılaştırılmaktadır ve σ bilinmemektedir; bu yüzden tek örneklem t-testi seçilmiştir.",
            f"Sipariş satırları bağımsız kabul edilmiştir. Sales sağa çarpıktır (çarpıklık = {skew1:.2f}) ve IQR yöntemiyle {out1:,} aykırı gözlem içerir; log(1 + Sales) dönüşümü çarpıklığı {skew_log:.2f}'e indirir. Sales normal dağılmasa da n = {s1['n']:,} büyük olduğundan CLT gereği x̄ yaklaşık normal kabul edilmiştir.",
            f"t = (x̄ − μ₀) / (s / √n) = ({s1['mean']:.4f} − 220) / ({s1['std']:.4f} / √{s1['n']}) = {s1['mean'] - 220:.4f} / {s1['se']:.4f} = {r1['statistic']:.4f}; df = n − 1 = {int(r1['df'])}.",
            ("|t| > t_α/2,n−1", "2 × P(T ≥ |t|)", "iki kuyruk alanının toplamı"),
            f"α = 0.05 düzeyinde ortalama satır tutarının 220 dolardan farklı olduğunu söylemek için yeterli kanıt yoktur. Fark yalnızca α = 0.10 düzeyinde anlamlıdır (gözlem birimi kontrolü için bkz. Bölüm 5.4).",
        ]),
        ("A.2 T2: Tek Örneklem Oran z-Testi", r2, [
            "H₀: p = 0.25; Hₐ: p ≠ 0.25.",
            "Çift yönlü.",
            "İki sonuçlu bir değişkenin oranı sabit bir oranla karşılaştırılmaktadır; bu yüzden tek örneklem oran z-testi seçilmiştir.",
            f"Sipariş satırları bağımsız kabul edilmiştir. np₀ = {s2['np0']:,.0f} ≥ 5 ve nq₀ = {s2['nq0']:,.0f} ≥ 5 olduğundan normal yaklaşım uygundur.",
            f"p̂ = {s2['x']}/{s2['n']} = {s2['p_hat']:.6f}; σ_p̂ = √(p₀q₀ / n) = √(0.25 × 0.75 / {s2['n']}) = {s2['se0']:.6f}; z = (p̂ − p₀) / σ_p̂ = ({s2['p_hat']:.6f} − 0.25) / {s2['se0']:.6f} = {r2['statistic']:.4f}.",
            ("|z| > z_α/2", "2 × P(Z ≥ |z|)", "iki kuyruk alanının toplamı"),
            f"α = 0.05 düzeyinde 200 dolar ve üzeri satırların oranı (%{s2['p_hat'] * 100:.2f}) %25'ten anlamlı biçimde farklıdır. α = 0.01 düzeyinde bu sonuca varılamaz (gözlem birimi kontrolü için bkz. Bölüm 5.4).",
        ]),
        ("A.3 T3: Bağımsız İki Örneklem t-Testi", r3, [
            "H₀: μ₁ ≤ μ₂; Hₐ: μ₁ > μ₂ (1: Technology, 2: Furniture).",
            "Tek yönlü, sağ kuyruk.",
            "İki bağımsız grubun ortalaması karşılaştırılmaktadır. Kitle standart sapmaları bilinmediği için örneklem varyanslarını (s₁², s₂²) kullanan iki örneklem t-testi seçilmiştir.",
            f"Gruplar bağımsız kabul edilmiştir; ancak bu iki kategoriden ürün içeren 2,773 siparişin 473'ünde iki kategori birlikte yer almaktadır. Aynı sipariş içindeki olası korelasyon bir sınırlılık olarak not edilmiştir (ek kontrolde p = 0.000128, karar değişmemektedir). Kitle varyansları bilinmediğinden s₁² ve s₂² ayrı ayrı kullanılmıştır. İki grup da sağa çarpıktır (Technology: çarpıklık = {skew3a:.2f}, {out3a:,} aykırı gözlem; Furniture: çarpıklık = {skew3b:.2f}, {out3b:,} aykırı gözlem); n₁ = {s3['n1']:,} ve n₂ = {s3['n2']:,} büyük olduğundan CLT'ye dayanılmıştır.",
            f"s₁²/n₁ = {s3['std1']:.2f}²/{s3['n1']} = {v3a:.2f}, s₂²/n₂ = {s3['std2']:.2f}²/{s3['n2']} = {v3b:.2f}; SE = √({v3a:.2f} + {v3b:.2f}) = {s3['se']:.4f}; t = (x̄₁ − x̄₂) / SE = ({s3['mean1']:.4f} − {s3['mean2']:.4f}) / {s3['se']:.4f} = {r3['statistic']:.4f}; df = ({v3a:.2f} + {v3b:.2f})² / [{v3a:.2f}²/{s3['n1'] - 1} + {v3b:.2f}²/{s3['n2'] - 1}] = {format_df(r3['df'])}.",
            ("t > t_α,df", "P(T ≥ t)", "sağ kuyruk alanı"),
            f"Teknoloji satırlarının ortalama tutarı Mobilya satırlarından anlamlı düzeyde yüksektir (fark +${s3['diff']:.2f}). Karar üç α düzeyinde de aynıdır.",
        ]),
        ("A.4 T4: Bağımlı İki Örneklem t-Testi", r4, [
            "H₀: μ_d ≤ 0; Hₐ: μ_d > 0 (d = 2018 harcaması − 2017 harcaması).",
            "Tek yönlü, sağ kuyruk.",
            "Aynı müşterilerin iki yıldaki harcaması karşılaştırılmaktadır. Gözlemler eşli olduğu için bağımlı örneklem t-testi seçilmiştir.",
            f"Müşteriler birbirinden bağımsız kabul edilmiştir. Fark serisinin çarpıklığı {skew4:.2f}'dur ve IQR yöntemiyle {out4} aykırı fark bulunur; n = {s4['n_pairs']} çift büyük olduğundan farkların ortalaması için CLT'ye dayanılmıştır.",
            f"t = (x̄_d − μ_d,0) / (s_d / √n) = ({s4['mean_diff']:.4f} − 0) / ({s4['std_diff']:.4f} / √{s4['n_pairs']}) = {s4['mean_diff']:.4f} / {s4['se_diff']:.4f} = {r4['statistic']:.4f}; df = n − 1 = {int(r4['df'])}.",
            ("t > t_α,n−1", "P(T ≥ t)", "sağ kuyruk alanı"),
            f"α = 0.05 düzeyinde müşteri harcamasının 2018'de arttığını söylemek için yeterli kanıt yoktur. p ≈ 0.0529 eşiğe çok yakındır ve α = 0.10 düzeyinde artış anlamlı bulunur (bkz. Bölüm 5.3).",
        ]),
        ("A.5 T5: İki Örneklem Oran z-Testi", r5, [
            "H₀: p₁ ≥ p₂; Hₐ: p₁ < p₂ (1: Corporate, 2: Consumer).",
            "Tek yönlü, sol kuyruk.",
            "İki bağımsız grupta iki sonuçlu bir olayın oranı karşılaştırılmaktadır; bu yüzden iki örneklem oran z-testi seçilmiştir.",
            f"Gözlem birimi sipariştir: Ship Days aynı siparişin bütün satırlarında aynı olduğundan her Order ID bir kez sayılmıştır. Siparişler ve gruplar bağımsız kabul edilmiştir. Ortak oran p_c ile {cells5}; tümü ≥ 5 olduğundan normal yaklaşım uygundur.",
            f"p̂₁ = {s5['x1']}/{s5['n1']} = {s5['p1']:.6f}, p̂₂ = {s5['x2']}/{s5['n2']} = {s5['p2']:.6f}; p_c = ({s5['x1']} + {s5['x2']}) / ({s5['n1']} + {s5['n2']}) = {s5['p_pool']:.6f}; SE = √[p_c(1 − p_c)(1/n₁ + 1/n₂)] = √[{s5['p_pool']:.6f} × {1 - s5['p_pool']:.6f} × (1/{s5['n1']} + 1/{s5['n2']})] = {s5['se']:.6f}; z = [(p̂₁ − p̂₂) − 0] / SE = (−{abs(s5['diff']):.6f}) / {s5['se']:.6f} = {r5['statistic']:.4f}.",
            ("z < −z_α", "P(Z ≤ z)", "sol kuyruk alanı"),
            f"α = 0.05 düzeyinde, 2 gün içinde kargoya verilen siparişlerin oranı Kurumsal segmentte (%{s5['p1'] * 100:.2f}) Bireysel segmenttekinden (%{s5['p2'] * 100:.2f}) anlamlı düzeyde düşüktür. α = 0.01 düzeyinde bu sonuca varılamaz.",
        ]),
    ]

    # Ayrı sayfa sonu paragrafı, önceki sayfa doluysa boş sayfa bırakır; bu yüzden başlık özelliği kullanılır
    add_h1(doc, "Ek A: T1–T5 11 Adımlık Test Dökümü").paragraph_format.page_break_before = True
    add_body(
        doc,
        "Bu ekte her test, yönergedeki 11 adımın sırasıyla verilmiştir. Ara değerler yuvarlanarak yazılmıştır; test "
        "istatistikleri ve p-değerleri yuvarlanmamış değerlerle hesaplanmıştır.",
    )
    for title, res, (hyp, side, reason, assume, calc, (region_rule, p_rule, tail), comment) in tests:
        add_h2(doc, title)
        steps = [
            f"Araştırma sorusu: {res['research_question']}",
            f"Hipotezler: {hyp}",
            f"Testin yönü: {side}",
            f"Test seçimi: {reason}",
            f"Varsayımlar: {assume}",
            f"Anlamlılık düzeyi: {alpha_txt}",
            f"Test istatistiği: {calc}",
            f"Ret bölgeleri ({region_rule}): {regions(res)}",
            f"p-değeri: {p_rule} = {res['p_value']:.6f} ({tail}).",
            f"Karar: {decisions(res)}",
            f"Yorum: {comment}",
        ]
        assert len(steps) == 11
        for no, txt in enumerate(steps, start=1):
            txt = re.sub(r"(?<=[<>=] )-(?=\d)", "−", txt)  # negatif sayılarda tek tip eksi işareti
            p = add_step(doc, no, txt)
            p.paragraph_format.keep_together = True
            if no in (1, 10):  # başlık altında veya sayfa başında tek satır kalmasın
                p.paragraph_format.keep_with_next = True


def build_docx_report(output_docx: Path = DOCX_OUTPUT_PATH) -> Path:
    """BLM2011 projesi için temiz ve düzenlenebilir .docx raporunu üretir."""
    data = load_all_project_data()
    desc_csv: pd.DataFrame = data["desc_csv"]
    cov_csv: pd.DataFrame = data["cov_csv"]
    alpha_csv: pd.DataFrame = data["alpha_csv"]
    verify_csv: pd.DataFrame = data["verify_csv"]
    unit_csv: pd.DataFrame = data["unit_csv"]
    paired_csv: pd.DataFrame = data["paired_csv"]
    bundle: Dict[str, Any] = data["bundle"]
    manual_results: Dict[str, Dict[str, Any]] = data["manual_results"]

    report_meta: Dict[str, Any] = bundle["report"]
    corr_df: pd.DataFrame = bundle["corr_matrix"]
    cat_summaries: Dict[str, pd.DataFrame] = bundle["cat_summaries"]

    sales_row = desc_csv.loc[desc_csv["Değişken"] == "Sales"].iloc[0]
    ship_row = desc_csv.loc[desc_csv["Değişken"] == "Ship Days"].iloc[0]
    max_stat_diff = float(verify_csv["İstatistik Farkı |Δ|"].max())
    max_p_diff = float(verify_csv["p-değeri Farkı |Δ|"].max())
    alpha_sensitive_count = int((alpha_csv["α Duyarlılığı"] == "Karar Değişiyor").sum())

    doc = Document()
    configure_document(doc)

    # =========================================================================
    # KAPAK SAYFASI (Sade akademik Word kapak düzeni)
    # =========================================================================
    sp_top = doc.add_paragraph()
    sp_top.paragraph_format.space_before = Pt(36)
    sp_top.paragraph_format.space_after = Pt(8)
    sp_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_formatted_text(
        sp_top,
        "YILDIZ TEKNİK ÜNİVERSİTESİ\nBİLGİSAYAR MÜHENDİSLİĞİ BÖLÜMÜ",
        size_pt=12.0,
        bold=True,
        color=C_HEADING2,
    )

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(24)
    p_title.paragraph_format.space_after = Pt(6)
    add_formatted_text(p_title, "BLM2011 İstatistik ve Olasılık Hesapları", size_pt=20.0, bold=True, color=C_HEADING1)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(24)
    add_formatted_text(p_sub, "Veri Setleri Üzerinde Hipotez Testlerinin Uygulanması — Proje Raporu", size_pt=12.5, color=C_MUTED)
    _set_paragraph_bottom_border(p_sub, color_hex="8FA8C8", sz="8")

    # Sade kapak bilgi tablosu
    cover_rows = [
        ["Ders", "BLM2011 İstatistik ve Olasılık Hesapları"],
        ["Proje Konusu", "Hipotez Testleri Projesi (5 Zorunlu Test, 11 Adımlık Manuel Çözüm ve Doğrulama)"],
        ["Öğrenciler", "Sema Almasri (26011603)\nBetül Temiz (24011043)"],
        ["Veri Seti", "Superstore Sales Forecasting Dataset (rohitsahoo/sales-forecasting)"],
        ["Veri Dosyası", f"train.csv ({report_meta['clean_rows']:,} sipariş satırı, {report_meta['date_min']} – {report_meta['date_max']})"],
        ["Kaggle Bağlantısı", KAGGLE_URL],
        ["GitHub Deposu", GITHUB_URL],
        ["Tarih", "Aralık 2026"],
    ]
    add_academic_table(
        doc,
        headers=["Proje Bilgisi", "Ayrıntı"],
        rows=cover_rows,
        col_widths_cm=[4.4, 12.2],
        alignments=["B", "L"],
        font_size_pt=9.8,
    )

    add_soft_note(
        doc,
        f"**Özet:** Bu raporda Superstore Sales veri seti (`train.csv`, N = {report_meta['clean_rows']:,}) ön işlemeden "
        f"geçirilmiş, nicel ve kategorik betimsel istatistikler ile değişkenler arası kovaryanslar hesaplanmıştır. "
        f"Ardından BLM2011 kapsamındaki 5 zorunlu hipotez testi (çift yönlü, sağ kuyruk ve sol kuyruk) formüllerle "
        f"11 adımda uygulanmıştır. Manuel sonuçlar scipy ve statsmodels ile doğrulanmıştır; en büyük fark test "
        f"istatistiğinde {max_stat_diff:.2e}, p-değerinde {max_p_diff:.2e}'dir. 5 testin {alpha_sensitive_count} tanesinde "
        f"karar, α ∈ {{0.01, 0.05, 0.10}} düzeylerinden hangisinin seçildiğine göre değişmektedir.",
    )

    doc.add_page_break()

    # =========================================================================
    # BÖLÜM 1: VERİ SETİ TANITIMI VE ÖN İŞLEME
    # =========================================================================
    add_h1(doc, "1. Veri Seti Tanıtımı ve Ön İşleme")
    add_body(
        doc,
        f"Çalışmada Kaggle'da açık erişimle sunulan Superstore Sales Forecasting Dataset (rohitsahoo/sales-forecasting, "
        f"dosya: `train.csv`) kullanılmıştır. Veri seti, ABD genelinde {report_meta['date_min']} ile "
        f"{report_meta['date_max']} arasında verilmiş perakende siparişlerin {report_meta['raw_rows']:,} satırından oluşur ve ham "
        f"hâlde 18 sütun içerir. **Her satır bir siparişin tamamı değil, siparişteki tek bir ürün kalemidir:** "
        f"{report_meta['raw_rows']:,} satır {report_meta['n_orders']:,} siparişe (Order ID) ve {report_meta['n_customers']:,} müşteriye aittir. "
        f"Bu raporda Sales \"satır tutarı\" olarak adlandırılmıştır. Yönerge en az 100 gözlem istemektedir; veri seti bu koşulu karşılar ve hem ortalama hem "
        f"oran testlerine uygundur.",
    )

    add_academic_table(
        doc,
        headers=["Değişken", "Tür", "Açıklama", "Kullanıldığı Yer"],
        rows=[list(v) for v in VARIABLE_TYPES],
        col_widths_cm=[3.7, 3.3, 6.2, 3.4],
        alignments=["B", "L", "L", "L"],
        font_size_pt=8.6,
        caption_above="Tablo 1.1: Analizde kullanılan değişkenler ve türleri.",
    )

    add_h2(doc, "1.1 Göreli Veri Yolu Çözümlemesi ve Okuma Adımları")
    add_body(
        doc,
        "Kodun başka bilgisayarlarda düzenleme gerektirmeden çalışması için `src/preprocess.py` modülünde kişisel mutlak "
        "dosya yolları yerine proje köküne (`PROJECT_ROOT = Path(__file__).resolve().parent.parent`) bağlı göreli yollar "
        "kullanılmıştır. `resolve_data_path()` fonksiyonu sırasıyla (1) açıkça verilen `filepath` parametresini, "
        "(2) `data/train.csv` yolunu ve (3) proje kökündeki `train.csv` yolunu dener. Dosyayı bulamazsa denediği yolları "
        "listeleyen bir `FileNotFoundError` üretir. Veri, "
        "`pd.read_csv(..., parse_dates=['Order Date', 'Ship Date'], dayfirst=True)` ile okunmuş, böylece gün/ay/yıl "
        "biçimindeki tarihler doğru dönüştürülmüştür. Sales sütunu `pd.to_numeric(..., errors='coerce')` ile sayısal "
        "(float) tipe çevrilmiştir.",
    )

    add_h2(doc, "1.2 Eksik Değer, Tekrarlı Satır ve IQR Aykırı Değer Analizi")
    add_body(
        doc,
        f"Ham veri {report_meta['raw_rows']:,} satır ve 18 sütundan oluşur. Row ID dahil edildiğinde tekrarlı satır sayısı "
        f"{report_meta['duplicate_rows']}'dır. Row ID hariç tutulduğunda 3406 ve 3407 numaralı satırlar (US-2015-150119, $281.372) "
        f"birebir aynıdır; bu satırlardan biri çıkarıldığında T1–T5 kararlarının hiçbiri değişmemektedir (T1 p = 0.0891, "
        f"T2 p = 0.0442, T3 p = 0.000103). Analizin dayandığı Sales, Order Date ve Ship Date sütunlarında eksik değer "
        f"bulunmadığı için hiçbir satır çıkarılmamıştır (N = {report_meta['clean_rows']:,}). Yalnızca Postal Code sütununda "
        f"{report_meta['postal_missing_filled']} eksik değer vardır; bu satırlar silinmemiş, 'Bilinmiyor' olarak "
        f"etiketlenmiştir.",
    )
    add_body(
        doc,
        "Mevcut sütunlardan beş yeni değişken türetilmiştir: Ship Days (siparişten kargoya verilişe kadar geçen gün), "
        "Order Year, Order Month, Log Sales ve High Value Line (Sales ≥ $200). Veri setinde teslim tarihi yoktur; Ship Date "
        "ürünün kargoya verildiği tarihtir, bu yüzden Ship Days teslimat süresi olarak yorumlanmamıştır.",
    )
    add_body(
        doc,
        f"Sales değişkeninde Q1 = ${float(sales_row['Q1 (%25)']):.3f}, Q3 = ${float(sales_row['Q3 (%75)']):.3f}, "
        f"IQR = ${float(sales_row['IQR']):.3f} olarak hesaplanmıştır. Üst sınır (Q3 + 1.5 × IQR) "
        f"${float(sales_row['IQR Üst Sınır']):.4f} değerindedir ve bu sınırın üzerinde {int(sales_row['Aykırı Sayısı']):,} (%{float(sales_row['Aykırı Oranı (%)']):.2f}) gözlem yer "
        f"alır. Bu gözlemler yüksek tutarlı satışlardır ve hatalı kayıt olduklarına dair bir belirti yoktur; bu yüzden veride bırakılmıştır. "
        f"Çarpıklığın ({float(sales_row['Çarpıklık (Skew)']):.2f}) etkisi Merkezi Limit Teoremi (CLT) ve log(1 + Sales) "
        f"görselleştirmesiyle değerlendirilmiştir. Ship Days değişkeninde (ortalama {float(ship_row['Ortalama']):.2f} gün, "
        f"medyan {float(ship_row['Medyan (Q2)']):.1f} gün) aykırı gözlem sayısı {int(ship_row['Aykırı Sayısı'])}'dır.",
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
    add_academic_table(
        doc,
        headers=["Değişken", "Sınıf", "Frekans", "Oran", "Toplam Satış", "Ort. Satış", "Medyan Satış"],
        rows=cat_rows,
        col_widths_cm=[2.3, 3.0, 1.7, 1.7, 3.0, 2.45, 2.45],
        alignments=["B", "L", "R", "R", "R", "R", "R"],
        font_size_pt=8.4,
        caption_above="Tablo 1.2: Kategorik değişkenlerin (Category, Segment, Region, Ship Mode) frekans ve satış özetleri.",
    )

    # =========================================================================
    # BÖLÜM 2: ARAŞTIRMA SORULARI VE HİPOTEZLER
    # =========================================================================
    add_h1(doc, "2. Araştırma Soruları ve Hipotezler")
    add_body(
        doc,
        "Yönergedeki beş zorunlu hipotez testinin her biri için Superstore verisine uygun bir araştırma sorusu yazılmıştır. "
        "T1 ve T2 çift yönlü, T3 ve T4 tek yönlü sağ kuyruk, T5 ise tek yönlü sol kuyruk testidir.",
    )

    test_order = ["one_sample_t", "one_prop_z", "two_sample_t", "paired_t", "two_prop_z"]
    hyp_rows: List[List[str]] = []
    for idx, key in enumerate(test_order, start=1):
        res = manual_results[key]
        hyp_rows.append(
            [
                f"T{idx}",
                _test_label(res["test_name"]),
                _short_dir(ALT_LABELS_TR[res["alternative"]]),
                res["research_question"],
                f"H₀: {res['h0']}\nHₐ: {res['ha']}".replace("200$", "$200"),
            ]
        )
    add_academic_table(
        doc,
        headers=["No", "Hipotez Testi", "Yön", "Araştırma Sorusu", "Hipotezler (H₀ / Hₐ)"],
        rows=hyp_rows,
        col_widths_cm=[0.9, 3.3, 1.7, 5.3, 5.4],
        alignments=["C", "B", "C", "L", "L"],
        font_size_pt=8.8,
        valign=WD_ALIGN_VERTICAL.TOP,
        caption_above="Tablo 2.1: Beş zorunlu hipotez testi için araştırma soruları, test yönleri ve H₀ / Hₐ ifadeleri.",
    )

    add_body(
        doc,
        "**Karşılaştırma değerleri:** μ₀ = 220 dolar ve p₀ = 0.25 dış bir kaynaktan alınmış standartlar değildir; proje için "
        "seçilmiş referans değerlerdir. p₀ = 0.25, \"her dört satırdan biri 200 dolar veya üzerindedir\" iddiasına karşılık gelir. "
        "T1 ve T2 sonuçları yalnızca bu değerlere göre yorumlanmalıdır.",
    )
    add_body(
        doc,
        "**Gözlem birimi:** T1, T2 ve T3 sipariş satırlarıyla, T4 müşterilerle, T5 siparişlerle yapılmıştır. Ship Days aynı "
        "siparişin bütün satırlarında aynı olduğu için T5'te satırların sayılması aynı bilgiyi tekrar tekrar saymak olurdu.",
    )

    # =========================================================================
    # BÖLÜM 3: YÖNTEMLER VE FORMÜLLER
    # =========================================================================
    add_h1(doc, "3. Yöntemler ve Formüller")
    add_body(
        doc,
        "Bütün testler `src/stats_manual.py` modülünde, hazır test fonksiyonu kullanılmadan, formüllerle ve 11 "
        "adımlık süreç izlenerek hesaplanmıştır. Örneklem istatistikleri (x̄, s², s, p̂, p_c, x̄_d, s_d, SE, df, t ve z) temel "
        "aritmetik ifadelerle kodlanmıştır. `scipy.stats.t` ve `scipy.stats.norm` yalnızca teorik dağılım tablosu okumak "
        "(PPF/CDF/SF) için kullanılmıştır. Her testin 11 adımı Ek A'da ayrı ayrı verilmiştir.",
    )

    add_h2(doc, "3.1 11 Adımlık Manuel Hipotez Testi Süreci")
    steps_11 = [
        "Adım 1–3 (Hipotez Kurulumu): Araştırma sorusu yazılır, H₀ ve Hₐ tanımlanır, testin tek yönlü (sağ/sol kuyruk) veya çift yönlü olduğu belirlenir.",
        "Adım 4–5 (Test Seçimi ve Varsayımlar): Uygun test gerekçesiyle seçilir. Bağımsızlık; ortalama testlerinde çarpıklık, IQR ile aykırı değerler ve Merkezi Limit Teoremi (CLT); oran testlerinde normal yaklaşım koşulları (T2: np₀ ≥ 5, nq₀ ≥ 5; T5: n₁p_c, n₂p_c, n₁(1 − p_c), n₂(1 − p_c) ≥ 5) değerlendirilir.",
        "Adım 6–9 (İstatistiksel Hesaplama): Birincil düzey α = 0.05, karşılaştırma düzeyleri α ∈ {0.01, 0.05, 0.10} olarak belirlenir. Test istatistiği, kritik değerler, ret bölgeleri ve p-değeri formülle hesaplanır.",
        "Adım 10–11 (Karar ve Yorum): Kritik değer ve p-değeri yöntemleri ayrı ayrı uygulanır, aynı kararı verip vermedikleri kontrol edilir ve sonuç araştırma sorusu çerçevesinde yorumlanır.",
    ]
    for s_txt in steps_11:
        add_bullet(doc, s_txt)

    add_h2(doc, "3.2 Kullanılan Formüller, Varsayımlar ve Doğrulama Yöntemi")
    formula_rows = [
        [
            "T1. Tek Örneklem Ortalama t",
            "t = (x̄ − μ₀) / (s / √n)",
            "df = n − 1\n(9799)",
            "σ bilinmiyor; n = 9,800 yeterince büyük olduğundan CLT gereği x̄ yaklaşık normal dağılır. Doğrulama: scipy.stats.ttest_1samp.",
        ],
        [
            "T2. Tek Örneklem Oran z",
            "z = (p̂ − p₀) / σ_p̂\nσ_p̂ = √(p₀q₀ / n),  q₀ = 1 − p₀",
            "N(0, 1)",
            "H₀ altında σ_p̂ kullanılır (np₀ = 2,450 ≥ 5, nq₀ = 7,350 ≥ 5). Doğrulama: proportions_ztest(prop_var=p0).",
        ],
        [
            "T3. Bağımsız 2 Örneklem t",
            "t = (x̄₁ − x̄₂) / √(s₁²/n₁ + s₂²/n₂)\ndf = (s₁²/n₁ + s₂²/n₂)² / [(s₁²/n₁)²/(n₁ − 1) + (s₂²/n₂)²/(n₂ − 1)]",
            f"df = {format_df(manual_results['two_sample_t']['df'])}",
            "σ₁ ve σ₂ bilinmiyor; s₁² ve s₂² ayrı ayrı kullanılır. Doğrulama: ttest_ind(equal_var=False).",
        ],
        [
            "T4. Bağımlı 2 Örneklem t",
            "t = (x̄_d − μ_d,0) / (s_d / √n)\ndᵢ = x_i,sonra − x_i,önce",
            f"df = n − 1\n({int(manual_results['paired_t']['df'])})",
            f"2017 ve 2018'de ortak {manual_results['paired_t']['sample_summary']['n_pairs']} müşteri eşleştirilmiştir (CLT geçerli). Doğrulama: scipy.stats.ttest_rel.",
        ],
        [
            "T5. İki Örneklem Oran z",
            "z = [(p̂₁ − p̂₂) − 0] / SE\nSE = √[p_c(1 − p_c)(1/n₁ + 1/n₂)]\np_c = (x₁ + x₂) / (n₁ + n₂)",
            "N(0, 1)",
            "n₁p_c, n₂p_c, n₁(1 − p_c) ve n₂(1 − p_c) ≥ 5. Doğrulama: proportions_ztest.",
        ],
    ]
    add_academic_table(
        doc,
        headers=["Test", "Formül", "Dağılım / df", "Varsayım, Varyans Kabulü ve Kütüphane Doğrulaması"],
        rows=formula_rows,
        col_widths_cm=[3.2, 5.8, 1.9, 5.7],
        alignments=["B", "L", "C", "L"],
        font_size_pt=8.4,
        caption_above="Tablo 3.1: Beş zorunlu hipotez testinin formülleri, serbestlik dereceleri ve kütüphane doğrulama fonksiyonları.",
    )
    add_body(
        doc,
        "`src/stats_verify.py` modülü bütün manuel sonuçları scipy.stats ve statsmodels ile bağımsız olarak doğrular. Tek "
        "örneklem oran z-testinde statsmodels, standart hatayı varsayılan olarak örneklem oranıyla (p̂) hesaplar. Ders "
        "formülü ise sıfır hipotezi altındaki standart hatayı (σ_p̂) kullanır. İki hesabın birebir örtüşmesi için prop_var=p0 "
        "parametresi açıkça verilmiştir.",
    )
    add_body(
        doc,
        "**Notasyon:** Formüller ders notlarındaki sembollerle yazılmıştır. Alternatif hipotez Hₐ ile gösterilmiş, tek "
        "yönlü testlerde H₀ ≤ veya ≥ ile yazılmıştır. Test istatistiği, H₀'ın eşitlik durumundaki değere göre hesaplanır.",
    )
    df3, t3 = manual_results["two_sample_t"]["df"], manual_results["two_sample_t"]["statistic"]
    crit3 = [", ".join(f"{t_dist.isf(a, v):.4f}" for a in ALPHA_LEVELS) for v in (df3, math.floor(df3))]
    p3 = [f"{t_dist.sf(t3, v):.6f}" for v in (df3, math.floor(df3))]
    assert crit3[0] == crit3[1] and p3[0] == p3[1], "T3 serbestlik derecesi notu güncellenmeli!"
    add_body(
        doc,
        f"**T3 serbestlik derecesi:** Ders notlarındaki örneklerde t tablosu kullanıldığı için kesirli df aşağı yuvarlanır "
        f"(18.85 → 18, 17.44 → 17). Burada dağılım yazılımla hesaplandığından df = {format_df(df3)} yuvarlanmadan kullanılmıştır. "
        f"df = {math.floor(df3)} alındığında kritik değerler ({crit3[1]}) ve p-değeri ({p3[1]}) verilen basamaklarda aynı kalır; "
        f"karar değişmez.",
    )

    # =========================================================================
    # BÖLÜM 4: HESAPLAMA SONUÇLARI VE GRAFİKLER
    # =========================================================================
    add_h1(doc, "4. Hesaplama Sonuçları ve Grafikler")

    add_h2(doc, "4.1 Nicel Betimsel İstatistikler")
    basic_rows = []
    outlier_rows = []
    for _, r in desc_csv.iterrows():
        vn = str(r["Değişken"])
        is_year = vn == "Order Year"  # yıllar binlik ayraçsız yazılır
        basic_rows.append(
            [
                vn,
                f"{int(r['N']):,}",
                f"{float(r['Ortalama']):.2f}" if is_year else f"{float(r['Ortalama']):,.2f}",
                f"{float(r['Medyan (Q2)']):.0f}" if is_year else f"{float(r['Medyan (Q2)']):,.2f}",
                f"{float(r['Varyans']):,.2f}",
                f"{float(r['Std. Sapma']):,.2f}",
                f"{float(r['Min']):.0f}" if is_year else f"{float(r['Min']):,.3f}",
                f"{float(r['Max']):.0f}" if is_year else f"{float(r['Max']):,.2f}",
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

    add_academic_table(
        doc,
        headers=["Değişken", "N", "Ortalama", "Medyan", "Varyans", "Std. Sapma", "Min", "Max"],
        rows=basic_rows,
        col_widths_cm=[2.5, 1.4, 2.0, 1.9, 2.6, 2.1, 1.9, 2.2],
        alignments=["B", "R", "R", "R", "R", "R", "R", "R"],
        font_size_pt=8.4,
        caption_above="Tablo 4.1a: Nicel değişkenlerin temel betimsel istatistikleri (kaynak: outputs/descriptive_stats.csv).",
    )
    add_academic_table(
        doc,
        headers=["Değişken", "Q1", "Q2", "Q3", "IQR", "Alt Sınır", "Üst Sınır", "Aykırı Sayı (%)", "Çarpıklık", "Basıklık"],
        rows=outlier_rows,
        col_widths_cm=[2.2, 1.3, 1.3, 1.3, 1.3, 1.6, 1.6, 2.6, 1.7, 1.7],
        alignments=["B", "R", "R", "R", "R", "R", "R", "R", "R", "R"],
        font_size_pt=8.2,
        caption_above="Tablo 4.1b: Çeyrekler (Q1, Q2, Q3), IQR sınırları, aykırı değerler ve dağılım şekil ölçütleri.",
    )

    add_academic_table(
        doc,
        headers=["Seri ($)", "n", "Ortalama", "Medyan", "Varyans", "Std. Sapma", "Min", "Max", "Q1", "Q3", "IQR", "Aykırı", "Çarpıklık"],
        rows=[
            [str(r["Değişken"]), f"{int(r['N'])}"]
            + [f"{float(r[k]):,.2f}" for k in ("Ortalama", "Medyan (Q2)")]
            + [f"{float(r['Varyans']):,.0f}"]
            + [f"{float(r[k]):,.2f}" for k in ("Std. Sapma", "Min", "Max", "Q1 (%25)", "Q3 (%75)", "IQR")]
            + [f"{int(r['Aykırı Sayısı'])}", f"{float(r['Çarpıklık (Skew)']):.2f}"]
            for _, r in paired_csv.iterrows()
        ],
        col_widths_cm=[1.5, 0.8, 1.35, 1.1, 1.5, 1.35, 1.55, 1.45, 1.15, 1.25, 1.25, 1.0, 1.35],
        alignments=["B"] + ["R"] * 12,
        font_size_pt=7.2,
        caption_above="Tablo 4.1c: T4'te eşleştirilen 552 müşterinin yıllık harcamaları ve fark serisi (d = 2018 − 2017).",
    )

    add_h2(doc, "4.2 Değişkenler Arası Kovaryans Matrisi ve Pearson Korelasyon Ek Notu")
    cov_cols = list(cov_csv.columns)
    add_academic_table(
        doc,
        headers=["Değişken"] + cov_cols,
        rows=[[str(idx)] + [f"{float(cov_csv.loc[idx, c]):,.4f}" for c in cov_cols] for idx in cov_csv.index],
        col_widths_cm=[3.4, 3.3, 3.3, 3.3, 3.3],
        alignments=["B", "R", "R", "R", "R"],
        font_size_pt=8.6,
        caption_above="Tablo 4.2a: Nicel değişkenler arası örneklem kovaryans matrisi (ddof=1; kaynak: outputs/covariance_matrix.csv).",
    )
    add_academic_table(
        doc,
        headers=["Değişken"] + cov_cols,
        rows=[[str(idx)] + [f"{float(corr_df.loc[idx, c]):.4f}" for c in cov_cols] for idx in corr_df.index],
        col_widths_cm=[3.4, 3.3, 3.3, 3.3, 3.3],
        alignments=["B", "R", "R", "R", "R"],
        font_size_pt=8.6,
        caption_above="Tablo 4.2b: Ek bilgi olarak Pearson korelasyon matrisi.",
    )
    add_body(
        doc,
        f"Sales değişkeninin Ship Days ile kovaryansı {float(cov_csv.loc['Sales', 'Ship Days']):.4f} "
        f"(Pearson r = {float(corr_df.loc['Sales', 'Ship Days']):.4f}), Order Year ile "
        f"{float(cov_csv.loc['Sales', 'Order Year']):.4f} (r = {float(corr_df.loc['Sales', 'Order Year']):.4f}), Order Month "
        f"ile {float(cov_csv.loc['Sales', 'Order Month']):.4f}'tür (r = {float(corr_df.loc['Sales', 'Order Month']):.4f}). "
        f"Korelasyon katsayılarının sıfıra çok yakın olması (|r| < 0.025), bu nicel değişkenler arasında kayda değer bir "
        f"doğrusal ilişki olmadığını göstermektedir.",
    )

    add_h2(doc, "4.3 Betimsel ve Kategorik Grafikler")
    log_sales = bundle["df"]["Log Sales"]
    log_out = detect_iqr_outliers(log_sales)
    ship_mode = int(bundle["df"]["Ship Days"].mode().iloc[0])
    add_body(
        doc,
        f"Sales (Şekil 4.1): Dağılım simetrik değildir, belirgin biçimde sağa çarpıktır (çarpıklık = "
        f"{float(sales_row['Çarpıklık (Skew)']):.2f}). Ortalama (${float(sales_row['Ortalama']):.2f}), az sayıdaki çok yüksek "
        f"tutarın etkisiyle medyanın (${float(sales_row['Medyan (Q2)']):.2f}) çok üzerindedir. Kutu grafiğindeki "
        f"{int(sales_row['Aykırı Sayısı']):,} aykırı gözlemin tamamı üst sınırın üzerindedir. Bu ölçekte gözlemlerin çoğu ilk "
        f"sütunda toplandığı için dağılımın ayrıntısı Şekil 4.2'den okunmalıdır.",
    )
    add_body(
        doc,
        f"log(1 + Sales) (Şekil 4.2): Dönüşüm çarpıklığı {float(log_sales.skew()):.2f}'e, aykırı gözlem sayısını "
        f"{log_out['Toplam Aykırı Sayısı']}'a düşürür. Ortalama ({float(log_sales.mean()):.2f}) ile medyan "
        f"({float(log_sales.median()):.2f}) birbirine yaklaşır; dağılım yaklaşık simetriktir. Hipotez testleri yine dolar "
        f"cinsinden Sales ile yapılmıştır; örneklem büyük olduğu için CLT'ye dayanılmıştır.",
    )
    add_body(
        doc,
        f"Ship Days (Şekil 4.3): Dağılım hafif sola çarpıktır (çarpıklık = {float(ship_row['Çarpıklık (Skew)']):.2f}) ve "
        f"ortalama ({float(ship_row['Ortalama']):.2f}) ile medyan ({float(ship_row['Medyan (Q2)']):.2f}) neredeyse aynıdır. En sık "
        f"görülen süre {ship_mode} gündür; 2 günde ikinci, daha küçük bir yığılma vardır. Bütün değerler IQR sınırları "
        f"içindedir, aykırı değer yoktur.",
    )
    order_year, order_month = (desc_csv.loc[desc_csv["Değişken"] == v].iloc[0] for v in ("Order Year", "Order Month"))
    month_counts = bundle["df"]["Order Month"].value_counts()
    year_counts = bundle["df"]["Order Year"].value_counts().sort_index()
    assert year_counts.index[-1] == year_counts.idxmax() and set(month_counts.index[:3]) == {9, 11, 12}
    add_body(
        doc,
        f"Order Year ve Order Month (Şekil 4.4): İki dağılım da hafif sola çarpıktır (çarpıklık = "
        f"{float(order_year['Çarpıklık (Skew)']):.2f} ve {float(order_month['Çarpıklık (Skew)']):.2f}) ve aykırı değer içermez. En çok "
        f"satır {year_counts.idxmax()} yılındadır ({year_counts.max():,}). Aylarda yığılma yılın sonundadır: eylül, kasım ve aralık "
        f"satırların %{month_counts.iloc[:3].sum() / month_counts.sum() * 100:.1f}'sini oluşturur.",
    )
    diff_row = paired_csv.iloc[2]
    add_body(
        doc,
        f"T4 fark serisi (Şekil 4.5): Dağılım sıfırın çevresinde toplanır ve hafif sağa çarpıktır (çarpıklık = "
        f"{float(diff_row['Çarpıklık (Skew)']):.2f}). Ortalama fark ${float(diff_row['Ortalama']):.2f}, medyan ${float(diff_row['Medyan (Q2)']):.2f}'dir. "
        f"İki uçta toplam {int(diff_row['Aykırı Sayısı'])} aykırı fark vardır; bu uç değerler standart sapmayı (${float(diff_row['Std. Sapma']):,.2f}) "
        f"büyütür.",
    )
    desc_figs = [
        ("01_sales_hist_boxplot.png", "Şekil 4.1: Sales ($) — Kutu grafiği (boxplot) ve histogram (sağa çarpık dağılım ve 1,145 IQR aykırı gözlem).", 15.0, 10.4),
        ("02_sales_log_hist_boxplot.png", "Şekil 4.2: log(1 + Sales) — Logaritmik dönüşüm sonrası simetrikleşen satış dağılımı.", 15.0, 10.4),
        ("03_ship_days_hist_boxplot.png", "Şekil 4.3: Ship Days (kargoya veriliş süresi, gün) — Kutu grafiği ve histogram (aykırı değer bulunmamaktadır).", 15.0, 10.4),
        ("11_order_year_month.png", "Şekil 4.4: Order Year ve Order Month — Kutu grafikleri ve histogramlar (aykırı değer bulunmamaktadır).", 15.6, 8.4),
        ("12_paired_difference.png", "Şekil 4.5: T4 fark serisi (d = 2018 − 2017 müşteri harcaması) — Kutu grafiği ve histogram (n = 552).", 15.0, 10.4),
        ("04_categorical_overview.png", "Şekil 4.6: Category, Segment, Region ve Ship Mode kategorik değişkenlerinin frekans ve yüzde dağılımları.", 15.6, 12.4),
        ("05_subcategory_sales.png", "Şekil 4.7: En yüksek toplam satışa sahip ilk 10 alt kategorinin toplam satışı ve satır başına ortalama satışı.", 15.6, 8.6),
    ]
    for fname, cap, mw, mh in desc_figs:
        add_figure(doc, PLOTS_DIR / fname, cap, max_width_cm=mw, max_height_cm=mh)

    add_h2(doc, "4.4 α ∈ {0.01, 0.05, 0.10} Karar Matrisi ve Kütüphane Doğrulaması")
    alpha_rows: List[List[str]] = []
    for _, r in alpha_csv.iterrows():
        df_str = str(r["df"])
        if df_str == "-":
            df_str = "—"
        alpha_rows.append(
            [
                _test_label(str(r["Test Adı"])),
                _short_dir(str(r["Yön"])),
                str(r["Dağılım"]).lower(),
                f"{float(r['Test İstatistiği']):.4f}",
                df_str,
                f"{float(r['p-değeri']):.6f}",
                _short_dec(str(r["α = 0.01"])),
                _short_dec(str(r["α = 0.05"])),
                _short_dec(str(r["α = 0.10"])),
                str(r["α Duyarlılığı"]),
            ]
        )
    add_academic_table(
        doc,
        headers=["Test Adı", "Yön", "Tip", "Stat", "df", "p-Değeri", "α = 0.01", "α = 0.05", "α = 0.10", "α Etkisi"],
        rows=alpha_rows,
        col_widths_cm=[3.2, 1.5, 0.75, 1.4, 1.4, 1.65, 1.5, 1.5, 1.5, 2.2],
        alignments=["B", "C", "C", "R", "R", "R", "C", "C", "C", "C"],
        highlight_decision_cols=[6, 7, 8],
        font_size_pt=8.1,
        caption_above="Tablo 4.3: Beş zorunlu test için α ∈ {0.01, 0.05, 0.10} karar matrisi (outputs/alpha_comparison.csv). Ret Yok = H₀ Reddedilemez; — = z-testinde serbestlik derecesi yoktur.",
    )

    ver_rows: List[List[str]] = []
    for _, r in verify_csv.iterrows():
        ver_rows.append(
            [
                _test_label(str(r["Test Adı"])),
                f"{float(r['Manuel İstatistik']):.6f}",
                f"{float(r['Kütüphane İstatistik']):.6f}",
                f"{float(r['İstatistik Farkı |Δ|']):.2e}",
                f"{float(r['Manuel p-değeri']):.6f}",
                f"{float(r['Kütüphane p-değeri']):.6f}",
                f"{float(r['p-değeri Farkı |Δ|']):.2e}",
                str(r["Doğrulama"]),
            ]
        )
    add_academic_table(
        doc,
        headers=["Test Adı", "Manuel Stat", "Kütüp. Stat", "|Δ| Stat", "Manuel p", "Kütüp. p", "|Δ| p", "Durum"],
        rows=ver_rows,
        col_widths_cm=[3.3, 1.9, 1.95, 1.9, 1.9, 1.9, 1.9, 1.85],
        alignments=["B", "R", "R", "R", "R", "R", "R", "C"],
        font_size_pt=8.8,
        caption_above="Tablo 4.4: Formüllerle yapılan manuel hesaplama ile scipy / statsmodels çıktılarının doğrulama tablosu (outputs/verification_comparison.csv).",
    )

    # 5 testin 11 adımlık temel hesaplama özeti
    detail_rows: List[List[str]] = []
    for idx, key in enumerate(test_order, start=1):
        res = manual_results[key]
        ss = res["sample_summary"]
        row_05 = res["alpha_table"].loc[res["alpha_table"]["Alpha (α)"] == 0.05].iloc[0]
        if key == "one_sample_t":
            obs_txt = f"n = {ss['n']:,}, x̄ = {ss['mean']:.2f}, s = {ss['std']:.2f},\nSE = {ss['se']:.4f}, μ₀ = {ss['mu0']:g}"
        elif key == "one_prop_z":
            obs_txt = f"x = {ss['x']:,}/{ss['n']:,}, p̂ = {ss['p_hat']:.4f},\np₀ = {ss['p0']:.2f}, σ_p̂ = {ss['se0']:.6f}"
        elif key == "two_sample_t":
            obs_txt = f"Tech: n₁ = {ss['n1']:,}, x̄₁ = {ss['mean1']:.2f};\nFurn: n₂ = {ss['n2']:,}, x̄₂ = {ss['mean2']:.2f};\ns₁ = {ss['std1']:,.2f}, s₂ = {ss['std2']:,.2f}, SE = {ss['se']:.2f}"
        elif key == "paired_t":
            obs_txt = f"n = {ss['n_pairs']} çift, 2018: {ss['mean_after']:,.2f},\n2017: {ss['mean_before']:,.2f}, x̄_d = +{ss['mean_diff']:.2f},\nSE_d = {ss['se_diff']:.2f}"
        else:
            obs_txt = f"Corp: {ss['x1']:,}/{ss['n1']:,} ({ss['p1']:.4f});\nCons: {ss['x2']:,}/{ss['n2']:,} ({ss['p2']:.4f});\np_c = {ss['p_pool']:.4f}, SE = {ss['se']:.6f}"
        if res["distribution"] == "z":
            df_txt = "df: — (z-testi)"
        else:
            df_txt = f"df = {format_df(res['df'])}"
        detail_rows.append(
            [
                f"T{idx}",
                _test_label(res["test_name"]),
                obs_txt,
                f"{row_05['Ret Bölgesi']}\n(Kritik: {row_05['Kritik Değer']})",
                f"{res['distribution']} = {res['statistic']:.4f}\n{df_txt}\np = {res['p_value']:.6f}",
                _short_dec(str(row_05["p-değeri Kararı"])),
            ]
        )
    add_academic_table(
        doc,
        headers=["No", "Test Adı", "Örneklem Özeti ve Standart Hata", "Ret Bölgesi (α = 0.05)", "Stat, df ve p", "α = 0.05"],
        rows=detail_rows,
        col_widths_cm=[0.8, 3.25, 4.75, 3.85, 2.4, 1.55],
        alignments=["C", "B", "L", "C", "R", "C"],
        highlight_decision_cols=[5],
        font_size_pt=8.8,
        caption_above="Tablo 4.5: Beş hipotez testi için 11 adımlık süreçten özetlenen örneklem değerleri, α = 0.05 ret bölgeleri ve kararlar.",
    )

    # 5 test × 3 alpha kritik değer ve ret bölgesi ayrıntı tablosu
    crit_rows: List[List[str]] = []
    for idx, key in enumerate(test_order, start=1):
        res = manual_results[key]
        for _, ar in res["alpha_table"].iterrows():
            crit_rows.append(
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
    add_academic_table(
        doc,
        headers=["No", "Test Adı", "α", "Kritik", "Ret Bölgesi", "Stat", "p-Değeri", "Kritik K.", "p Kararı"],
        rows=crit_rows,
        col_widths_cm=[0.75, 4.7, 0.85, 1.45, 3.55, 1.25, 1.45, 1.3, 1.3],
        alignments=["C", "B", "C", "C", "C", "R", "R", "C", "C"],
        highlight_decision_cols=[7, 8],
        font_size_pt=8.0,
        caption_above="Tablo 4.6: Beş test için α ∈ {0.01, 0.05, 0.10} kritik değerleri, ret bölgeleri ve kritik/p-değeri yöntem uyumu.",
    )

    add_h2(doc, "4.5 Hipotez Testleri Teorik Dağılım Grafikleri (α = 0.01, 0.05, 0.10)")
    test_figs = [
        ("06_test1_one_sample_t.png", f"Şekil 4.8: Test 1 — Tek Örneklem Ortalama t-Testi teorik dağılım grafiği (t = {manual_results['one_sample_t']['statistic']:.4f}, p = {manual_results['one_sample_t']['p_value']:.6f}); α = 0.01, 0.05 ve 0.10 kritik değerleri ve ret bölgeleri birlikte gösterilmiştir."),
        ("07_test2_one_prop_z.png", f"Şekil 4.9: Test 2 — Tek Örneklem Oran z-Testi teorik dağılım grafiği (z = {manual_results['one_prop_z']['statistic']:.4f}, p = {manual_results['one_prop_z']['p_value']:.6f}); α = 0.01, 0.05 ve 0.10 kritik değerleri ve ret bölgeleri birlikte gösterilmiştir."),
        ("08_test3_two_sample_t.png", f"Şekil 4.10: Test 3 — Bağımsız İki Örneklem t-Testi teorik dağılım grafiği (t = {manual_results['two_sample_t']['statistic']:.4f}, p = {manual_results['two_sample_t']['p_value']:.6f}); α = 0.01, 0.05 ve 0.10 kritik değerleri ve ret bölgeleri birlikte gösterilmiştir."),
        ("09_test4_paired_t.png", f"Şekil 4.11: Test 4 — Bağımlı İki Örneklem t-Testi teorik dağılım grafiği (t = {manual_results['paired_t']['statistic']:.4f}, p = {manual_results['paired_t']['p_value']:.6f}); α = 0.01, 0.05 ve 0.10 kritik değerleri ve ret bölgeleri birlikte gösterilmiştir."),
        ("10_test5_two_prop_z.png", f"Şekil 4.12: Test 5 — İki Örneklem Oran z-Testi teorik dağılım grafiği (z = {manual_results['two_prop_z']['statistic']:.4f}, p = {manual_results['two_prop_z']['p_value']:.6f}); α = 0.01, 0.05 ve 0.10 kritik değerleri ve ret bölgeleri birlikte gösterilmiştir."),
    ]
    for fname, cap in test_figs:
        add_figure(doc, PLOTS_DIR / fname, cap, max_width_cm=15.0, max_height_cm=10.3)

    # =========================================================================
    # BÖLÜM 5: BULGULARIN YORUMU
    # =========================================================================
    add_h1(doc, "5. Bulguların Yorumu")

    r1t = manual_results["one_sample_t"]
    r1p = manual_results["one_prop_z"]
    r2t_full = manual_results["two_sample_t"]
    rpair = manual_results["paired_t"]
    r2p = manual_results["two_prop_z"]
    ps = rpair["sample_summary"]

    add_h2(doc, "5.1 Manuel Hesaplama ve Kütüphane Doğrulama Hassasiyeti")
    add_body(
        doc,
        f"Beş testin tamamında formüllerle hesaplanan istatistikler ve p-değerleri, scipy.stats ve statsmodels "
        f"çıktılarıyla makine hassasiyeti düzeyinde eşleşmektedir. İstatistikteki en büyük fark |Δ| = {max_stat_diff:.2e}'dır "
        f"({verify_csv.loc[verify_csv['İstatistik Farkı |Δ|'].idxmax(), 'Test Adı']}). "
        f"p-değerindeki en büyük fark {max_p_diff:.2e}'dir. Bu uyum, kütüphane parametrelerinin manuel formüllerle aynı "
        f"hesabı yaptığını gösterir: tek örneklem oran z-testinde prop_var=p0 standart hatayı p₀ ile, bağımsız iki örneklem "
        f"t-testinde `equal_var=False` ise s₁² ve s₂²'yi ayrı ayrı kullanır.",
    )

    add_h2(doc, "5.2 Anlamlılık Düzeyi (α ∈ {0.01, 0.05, 0.10}) Değişiminin Kararlara Etkisi")
    add_body(
        doc,
        "Anlamlılık düzeyi α, gerçekte doğru olan bir sıfır hipotezini reddetme (I. Tip Hata) olasılığıdır. α küçüldükçe "
        "(0.10 → 0.05 → 0.01) kritik değer mutlak değerce büyür, ret bölgesi daralır ve H₀'ı reddetmek için daha güçlü "
        "kanıt gerekir.",
    )
    add_body(
        doc,
        "α'yı küçültmek I. Tip Hata olasılığını düşürür. Buna karşılık, örneklem büyüklüğü aynı kaldığında daralan ret "
        "bölgesi, gerçekte yanlış olan H₀'ı reddedememe (II. Tip Hata, β) riskini artırır ve testin gücünü (1 − β) azaltır.",
    )
    add_body(
        doc,
        f"Dört testte karar α'ya göre değişmektedir. T1 (t = {r1t['statistic']:.4f}, p = {r1t['p_value']:.6f}) ve T4 "
        f"(t = {rpair['statistic']:.4f}, p = {rpair['p_value']:.6f}) için H₀ yalnızca α = 0.10 düzeyinde reddedilir. T2 "
        f"(z = {r1p['statistic']:.4f}, p = {r1p['p_value']:.6f}) ve T5 (z = {r2p['statistic']:.4f}, p = {r2p['p_value']:.6f}) için H₀, "
        f"α = 0.05 ve α = 0.10 düzeylerinde reddedilir, α = 0.01 düzeyinde reddedilemez.",
    )
    add_body(
        doc,
        f"Yalnızca T3'ün kararı (t = {r2t_full['statistic']:.4f}, p = {r2t_full['p_value']:.6f}) değişmez: H₀ üç düzeyde de "
        f"reddedilir. Tablo 5.1, iki hata türünün her testte ne anlama geldiğini gösterir. H₀ reddedildiyse yalnızca I. Tip, "
        f"reddedilemediyse yalnızca II. Tip hata yapılmış olabilir.",
    )
    add_academic_table(
        doc,
        headers=["Test", "I. Tip Hata", "II. Tip Hata", "Olası hata (α = 0.05)"],
        rows=[
            [f"T{no}", *ERROR_MEANINGS[key], "I. Tip" if manual_results[key]["p_value"] < 0.05 else "II. Tip"]
            for no, key in enumerate(test_order, start=1)
        ],
        col_widths_cm=[1.1, 6.6, 6.4, 2.5],
        alignments=["B", "L", "L", "C"],
        font_size_pt=8.6,
        caption_above="Tablo 5.1: I. ve II. Tip hataların testlerdeki anlamı.",
    )
    add_body(
        doc,
        f"T4 (p = {rpair['p_value']:.6f}) ve T2 (p = {r1p['p_value']:.6f}) 0.05 eşiğine yakındır. Örneğin T4'te α = 0.05 yerine 0.10 "
        f"seçmek, harcama artmamışken arttığını söyleme riskini büyütür; α = 0.05'te kalmak ise gerçek bir artışı kaçırma riskini "
        f"artırır. α sonuç görüldükten sonra seçilmemelidir; bu yüzden birincil düzey 0.05 olarak sabit tutulmuş, diğer iki düzey "
        f"karşılaştırma için verilmiştir.",
    )

    add_h2(doc, "5.3 Bağımlı t-Testinde Sınır Etkisi (n = 552, p = 0.0529) ve Alan Yorumu")
    add_soft_note(
        doc,
        f"Hem 2017 hem 2018 yılında alışveriş yapan aynı n = {ps['n_pairs']} müşterinin yıllık toplam harcama ortalaması "
        f"${ps['mean_before']:,.2f}'den ${ps['mean_after']:,.2f}'ye çıkmıştır (x̄_d = +${ps['mean_diff']:,.2f}, "
        f"s_d = ${ps['std_diff']:,.2f}, SE_d = ${ps['se_diff']:,.2f}). t = {rpair['statistic']:.4f} (df = {int(rpair['df'])}) "
        f"için sağ kuyruk p-değeri {rpair['p_value']:.6f}'dir (≈ 0.0529). Bu değer 0.05 eşiğinin yalnızca 0.0029 "
        f"üzerindedir. Dolayısıyla H₀, α = 0.05 düzeyinde (t_kr = 1.6476) reddedilememiş, α = 0.10 düzeyinde "
        f"(t_kr = 1.2831) reddedilmiştir. Sonuç eşiğe bu kadar yakınken tek bir α düzeyine bakmak yeterli değildir; tam "
        f"p-değeri, etki büyüklüğü (+${ps['mean_diff']:,.2f}) ve farklı α düzeylerindeki kararlar birlikte raporlanmalıdır.",
    )
    cov = paired_coverage(bundle["df"])
    t4_all = unit_csv[(unit_csv["Test"] == "T4") & (unit_csv["Rol"] == "Kontrol")].iloc[0]
    assert t4_all["α = 0.05"] == "H₀ Red" and t4_all["α = 0.01"] != "H₀ Red"
    add_body(
        doc,
        f"T4 yalnızca iki yılda da alışveriş yapan müşterileri kapsar. 2017'de {cov['before']}, 2018'de {cov['after']} müşteri "
        f"alışveriş yapmış, bunların {cov['both']}'si iki yılda da görülmüştür. Yalnızca bir yılda alışveriş yapan {cov['excluded']} "
        f"müşteri eşleştirilemediği için dışarıda kalmıştır; sonuç bütün müşterilere genellenemez. Bu müşterilerin alışverişsiz "
        f"yılı 0 dolar sayılırsa (n = {t4_all['n']}) t = {t4_all['Test İstatistiği']:.4f}, p = {t4_all['p-değeri']:.6f} bulunur ve H₀, "
        f"α = 0.05 düzeyinde reddedilir. Yani T4'ün kararı hangi müşterilerin kapsandığına bağlıdır.",
    )
    s1t, s1p = r1t["sample_summary"], r1p["sample_summary"]
    s2t, s2p = r2t_full["sample_summary"], r2p["sample_summary"]
    order_mean = float(bundle["df"].groupby("Order ID")["Sales"].sum().mean())
    add_body(
        doc,
        f"T1'de ortalama satır tutarı (${s1t['mean']:.2f}) 220 dolardan ${s1t['mean'] - s1t['mu0']:.2f} yüksektir, ancak "
        f"bu fark α = 0.05 düzeyinde anlamlı değildir (p = {r1t['p_value']:.6f}). Bu değer bir siparişin toplam tutarı değildir: "
        f"sipariş başına ortalama toplam ${order_mean:.2f}'dir. Bu yüzden T1 sonucu sipariş başına gelir veya bütçe tahmini için "
        f"kullanılmamalıdır.",
    )
    add_body(
        doc,
        f"T2'de 200 dolar ve üzeri satırların oranı (%{s1p['p_hat'] * 100:.2f}) α = 0.05 düzeyinde %25'ten anlamlı biçimde "
        f"farklıdır (p = {r1p['p_value']:.6f}), α = 0.01 düzeyinde değildir. Aradaki "
        f"+{(s1p['p_hat'] - s1p['p0']) * 100:.2f} yüzde puanlık fark uygulamada küçüktür; bu kadar küçük bir farkın anlamlı "
        f"çıkmasında örneklemin büyüklüğü (n = {s1p['n']:,}) etkilidir.",
    )
    add_body(
        doc,
        f"T3'te ortalama satır tutarı Teknoloji (Technology) kategorisinde ${s2t['mean1']:.2f}, Mobilya (Furniture) "
        f"kategorisinde ${s2t['mean2']:.2f}'tir; aradaki +${s2t['diff']:.2f}'lik fark anlamlıdır (p = {r2t_full['p_value']:.6f}).",
    )
    add_body(
        doc,
        f"T5'te 2 gün içinde kargoya verilen siparişlerin oranı Kurumsal (Corporate) segmentte %{s2p['p1'] * 100:.2f}, Bireysel "
        f"(Consumer) segmentte %{s2p['p2'] * 100:.2f}'dır. {abs(s2p['diff']) * 100:.2f} yüzde puanlık fark α = 0.05 düzeyinde anlamlıdır "
        f"(p = {r2p['p_value']:.6f}). Test farkın nedenini göstermez: kargoya veriliş süresi seçilen kargo moduna (Ship Mode) da "
        f"bağlıdır ve bu etken teste dahil edilmemiştir.",
    )

    add_h2(doc, "5.4 Gözlem Birimi Kontrolü ve Sınırlılıklar")
    multi = bundle["df"].groupby("Order ID").size()
    add_body(
        doc,
        f"{len(multi):,} siparişin {int((multi > 1).sum()):,}'ü birden çok satır içerir. Aynı siparişin satırları ilişkili "
        f"olabileceği için T1, T2 ve T3 her siparişin dosyadaki ilk satırıyla (n = {len(one_row_per_order(bundle['df'])):,}) tekrarlanmıştır. "
        f"T5'in ana analizi sipariş bazındadır; satır bazındaki sonucu karşılaştırma için verilmiştir.",
    )
    unit_rows = [
        [
            str(r["Test"]),
            str(r["Rol"]),
            str(r["Gözlem Birimi"]),
            str(r["n"]),
            f"{float(r['Test İstatistiği']):.4f}",
            f"{float(r['p-değeri']):.6f}",
            *(_short_dec(str(r[f"α = {a}"])) for a in ("0.01", "0.05", "0.10")),
        ]
        for _, r in unit_csv.iterrows()
    ]
    add_academic_table(
        doc,
        headers=["Test", "Rol", "Gözlem Birimi", "n", "Stat", "p-Değeri", "α = 0.01", "α = 0.05", "α = 0.10"],
        rows=unit_rows,
        col_widths_cm=[1.0, 1.9, 4.3, 2.3, 1.4, 1.6, 1.4, 1.4, 1.4],
        alignments=["C", "L", "L", "R", "R", "R", "C", "C", "C"],
        highlight_decision_cols=[6, 7, 8],
        font_size_pt=8.1,
        caption_above="Tablo 5.2: Testlerin farklı gözlem birimiyle tekrarı (outputs/unit_check.csv).",
    )
    chk = {t: unit_csv[(unit_csv["Test"] == t) & (unit_csv["Rol"] == "Kontrol")].iloc[0] for t in ("T1", "T2", "T3", "T5")}
    levels = ("α = 0.01", "α = 0.05", "α = 0.10")
    assert all(chk[t][a] != "H₀ Red" for t in ("T1", "T2") for a in levels)
    assert all(chk[t][a] == "H₀ Red" for t in ("T3", "T5") for a in levels)
    add_body(
        doc,
        f"T3'ün kararı değişmez: H₀ üç düzeyde de reddedilir (p = {chk['T3']['p-değeri']:.6f}). T1 ve T2'de ise sipariş başına tek satır "
        f"alındığında H₀ hiçbir düzeyde reddedilemez (p = {chk['T1']['p-değeri']:.6f} ve {chk['T2']['p-değeri']:.6f}). Bu değişimde gözlem "
        f"sayısının yarıya inmesi ve çok satırlı siparişlerin ağırlığının azalması da etkilidir. Yine de T1'in α = 0.10, T2'nin "
        f"α = 0.05 ve 0.10 düzeylerindeki ret kararları gözlem birimine duyarlıdır ve kesin bulgu sayılmamalıdır.",
    )
    add_body(
        doc,
        f"T5'te satırların sayılması p-değerini {r2p['p_value']:.6f}'den {chk['T5']['p-değeri']:.6f}'ya düşürür ve α = 0.01 kararını "
        f"değiştirir. Aynı bilgi birden çok kez sayıldığında gözlem sayısı yapay olarak artar ve standart hata olduğundan küçük "
        f"görünür; bu yüzden sipariş bazındaki sonuç esas alınmıştır.",
    )
    add_body(
        doc,
        f"Kalan sınırlılık: {report_meta['n_orders']:,} sipariş {report_meta['n_customers']:,} müşteriye aittir. Aynı müşterinin farklı "
        f"siparişleri de ilişkili olabilir; T5'teki bağımsızlık kabulü bu açıdan yaklaşıktır.",
    )

    # =========================================================================
    # BÖLÜM 6: KAYNAKÇA VE DEPO BİLGİLERİ
    # =========================================================================
    add_h1(doc, "6. Kaynakça ve Depo Bilgileri")
    add_bullet(doc, f"Veri Seti (Kaggle): Rohit Sahoo, Sales Forecasting — Superstore Sales Dataset (train.csv), {KAGGLE_URL}")
    add_bullet(doc, f"Proje GitHub Deposu: {GITHUB_URL}")
    add_bullet(doc, "Ders Kaynağı: Yıldız Teknik Üniversitesi, BLM2011 İstatistik ve Olasılık Hesapları Dersi — Ders Notları ve Proje Ödevi Yönergesi (Aralık 2026).")
    add_bullet(
        doc,
        "Python Kütüphaneleri: pandas (https://pandas.pydata.org), NumPy (https://numpy.org), SciPy scipy.stats "
        "(https://docs.scipy.org/doc/scipy/reference/stats.html), Statsmodels (https://www.statsmodels.org), "
        "Matplotlib (https://matplotlib.org), Seaborn (https://seaborn.pydata.org), Streamlit (https://docs.streamlit.io), "
        "python-docx (https://python-docx.readthedocs.io).",
    )
    add_body(
        doc,
        "Proje kökündeki `README.md` dosyasında kurulum (`pip install -r requirements.txt`), komut satırından çalıştırma "
        "adımları (`python -m src.preprocess`, `python -m src.stats_manual`, `python -m src.stats_verify`, "
        "`python -m src.plots`), rapor betiği (`python rapor/build_report_docx.py`) ve arayüzün kullanımı anlatılmaktadır. Web arayüzü `streamlit run app.py` komutuyla açılır ve "
        "dört sekmeden oluşur: Veri & Betimsel, Test Seçimi (5 zorunlu testin varsayılan senaryosu veya özel "
        "parametrelerle canlı hesaplama ve 11 adımlık rapor), Alpha Karşılaştırma ve Grafikler (`outputs/plots/` klasörüne "
        "PNG kaydetme destekli).",
    )

    # =========================================================================
    # BÖLÜM 7: KATKI DAĞILIMI VE ARAÇ KULLANIMI
    # =========================================================================
    add_h1(doc, "7. Katkı Dağılımı ve Araç Kullanımı")
    contrib_rows = [
        [
            "Sema Almasri\n(26011603)",
            "Veri Ön İşleme, Manuel İstatistik Motoru ve Arayüz",
            "src/preprocess.py, src/stats_manual.py, app.py, data/train.csv",
            "Göreli veri yolu çözümlemesi, dayfirst=True ve eksik/aykırı kontrolü, 5 testin 11 adımlık formül kodlaması ve 4 sekmeli Streamlit arayüzü.",
        ],
        [
            "Betül Temiz\n(24011043)",
            "Kütüphane Doğrulaması, Görselleştirme, Raporlama ve Dokümantasyon",
            "src/stats_verify.py, src/plots.py, README.md, rapor/build_report_docx.py",
            "scipy/statsmodels doğrulama fark tabloları, 12 PNG grafik üretimi ve etiket iyileştirmeleri, α duyarlılık analizi, README ve düzenlenebilir Word raporu.",
        ],
        [
            "Ortak Çalışma",
            "Araştırma Soruları, Varsayım İncelemesi ve Son Kontrol",
            "outputs/*.csv, outputs/plots/*.png, rapor/BLM2011_Proje_Raporu.docx",
            "5 araştırma sorusu ve H₀/Hₐ tasarımı, CLT ve normal yaklaşım varsayımlarının değerlendirmesi, CSV–arayüz–Word çapraz doğrulaması ve sunum hazırlığı.",
        ],
    ]
    add_academic_table(
        doc,
        headers=["Öğrenci / Rol", "Sorumluluk Alanı", "İlgili Dosyalar", "Gerçekleştirilen Katkılar"],
        rows=contrib_rows,
        col_widths_cm=[2.8, 3.4, 3.9, 6.5],
        alignments=["B", "L", "L", "L"],
        font_size_pt=8.4,
        caption_above="Tablo 7.1: Grup üyeleri arasında iş bölümü ve teknik katkı dağılımı.",
    )
    add_body(
        doc,
        "Bu projede yapay zeka destekli geliştirme araçlarından yararlanılmıştır. Araçlar kodun modüllere ayrılması, "
        "Streamlit arayüzünün iyileştirilmesi, grafik yerleşimlerinin düzenlenmesi, Word raporunu üreten betiğin "
        "hazırlanması, rapor metninin dil düzenlemesi, formül gösterimlerinin ders notlarıyla uyumlu hâle getirilmesi, "
        "T5'in sipariş bazına taşınması, gözlem birimi kontrolünün eklenmesi, Bölüm 4.3 ve Bölüm 5'teki yorumlar ile Ek A'nın "
        "yazımı için kullanılmıştır. Manuel hesapların doğruluğu, `src/stats_verify.py` içinde scipy ve statsmodels sonuçlarıyla "
        "karşılaştırılarak denetlenmiştir (Tablo 4.4).",
    )

    # =========================================================================
    # EK A: 11 ADIMLIK TEST DÖKÜMÜ
    # =========================================================================
    add_appendix_steps(doc, manual_results)

    output_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_docx))
    return output_docx


if __name__ == "__main__":
    out_path = build_docx_report()
    print(f"Word raporu üretildi: {out_path} ({out_path.stat().st_size:,} bayt)")
