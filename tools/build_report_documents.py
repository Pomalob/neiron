#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Сборка reports/ОТЧЁТ.docx и reports/ОТЧЁТ.pdf из reports/ОТЧЁТ.md.

Требования к окружению:
  * python-docx, markdown-it-py, pypdf (устанавливаются в .venv);
  * WordCraft CLI (конвертация DOCX -> PDF): wordcraft-cli в PATH или
    переменная WORDCRAFT_CLI, либо стандартный путь
    C:\\Program Files\\WordCraft\\wordcraft-cli.exe.

Скрипт:
  1) разбирает markdown (заголовки, абзацы, списки, таблицы, блоки кода);
  2) собирает DOCX с титульным листом, оглавлением (с номерами страниц),
     колонтитулом с номером страницы, таблицами с повторяющейся шапкой
     (широкие таблицы — на альбомных страницах);
  3) конвертирует DOCX в PDF через WordCraft и уточняет номера страниц
     оглавления по фактической разбивке PDF (2–3 итерации);
  4) сверяет все ячейки таблиц DOCX с исходным markdown.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import (
    WD_ALIGN_PARAGRAPH,
    WD_LINE_SPACING,
    WD_TAB_ALIGNMENT,
    WD_TAB_LEADER,
)
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from markdown_it import MarkdownIt
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "reports" / "ОТЧЁТ.md"
DOCX_PATH = ROOT / "reports" / "ОТЧЁТ.docx"
PDF_PATH = ROOT / "reports" / "ОТЧЁТ.pdf"

BODY_FONT = "Times New Roman"
CODE_FONT = "Courier New"
BLACK = RGBColor(0, 0, 0)
ZERO_WIDTH = "\u200b"

PAGE_W = 21.0
PAGE_H = 29.7
PORTRAIT = dict(left=3.0, right=1.5, top=2.0, bottom=2.0)
LANDSCAPE = dict(left=2.0, right=2.0, top=1.5, bottom=1.5)

TABLE_BORDER = "A6A6A6"
TABLE_HEADER_FILL = "E2E8F0"
TABLE_BAND_FILL = "F7F9FC"
CODE_FILL = "F4F5F7"

# Таблицы с числом столбцов >= этого значения выводятся на альбомной странице.
LANDSCAPE_MIN_COLS = 10


# --------------------------------------------------------------------------
# Вспомогательные функции для DOCX
# --------------------------------------------------------------------------
def _set_rfonts(rpr, name: str) -> None:
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        rf.attrib.pop(qn(attr), None)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(attr), name)


def set_run_font(
    run,
    name: str,
    size: float,
    *,
    bold: bool | None = None,
    italic: bool | None = None,
    color: RGBColor = BLACK,
) -> None:
    run.font.name = name
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    run.font.color.rgb = color
    _set_rfonts(run._element.get_or_add_rPr(), name)


def style_font(
    style,
    name: str,
    size: float,
    *,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = BLACK,
) -> None:
    rpr = style.element.get_or_add_rPr()
    _set_rfonts(rpr, name)
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = color
    color_el = rpr.find(qn("w:color"))
    if color_el is not None:
        for attr in ("w:themeColor", "w:themeShade", "w:themeTint"):
            color_el.attrib.pop(qn(attr), None)


def set_cell_shading(cell, fill: str) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    shd = tcpr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        valign = tcpr.find(qn("w:vAlign"))
        if valign is not None:
            valign.addprevious(shd)
        else:
            tcpr.append(shd)
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)


def set_paragraph_shading(paragraph, fill: str) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    anchor = None
    for tag in ("w:tabs", "w:spacing", "w:ind", "w:jc", "w:rPr", "w:sectPr"):
        anchor = ppr.find(qn(tag))
        if anchor is not None:
            break
    if anchor is not None:
        anchor.addprevious(shd)
    else:
        ppr.append(shd)


def set_hanging_indent(paragraph, left_cm: float, hanging_cm: float) -> None:
    paragraph.paragraph_format.left_indent = Cm(left_cm)
    ind = paragraph._p.get_or_add_pPr().find(qn("w:ind"))
    ind.attrib.pop(qn("w:firstLine"), None)
    ind.set(qn("w:hanging"), str(int(round(hanging_cm * 567))))


def add_page_field(paragraph, size: float = 10.0) -> None:
    run = paragraph.add_run()
    set_run_font(run, BODY_FONT, size, bold=False, italic=False, color=BLACK)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    txt = OxmlElement("w:t")
    txt.text = "1"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    for el in (fld_begin, instr, fld_sep, txt, fld_end):
        run._r.append(el)


TBLPR_ORDER = [
    "tblStyle", "tblpPr", "tblOverlap", "bidiVisual",
    "tblStyleRowBandSize", "tblStyleColBandSize", "tblW", "jc",
    "tblCellSpacing", "tblInd", "tblBorders", "shd", "tblLayout",
    "tblCellMar", "tblLook", "tblCaption", "tblDescription",
]


def reorder_tblpr(tblpr) -> None:
    order = {qn(f"w:{n}"): i for i, n in enumerate(TBLPR_ORDER)}
    children = list(tblpr)
    children.sort(key=lambda el: order.get(el.tag, len(order)))
    for el in children:
        tblpr.remove(el)
    for el in children:
        tblpr.append(el)


# --------------------------------------------------------------------------
# Разбор markdown
# --------------------------------------------------------------------------
def parse_tokens(md_text: str):
    md = MarkdownIt("commonmark").enable("table")
    return md.parse(md_text)


def inline_plain(children) -> str:
    """Текст inline-токенов без разметки."""
    out: list[str] = []
    for ch in children or []:
        if ch.type in ("text", "code_inline"):
            out.append(ch.content)
        elif ch.type in ("softbreak", "hardbreak"):
            out.append(" ")
        elif ch.type == "image":
            out.append(ch.content or "")
    return re.sub(r"\s+", " ", "".join(out)).strip()


def parse_tables(tokens):
    """Вернуть dict: индекс table_open -> (rows, index после table_close).

    rows — список строк; ячейка — список inline-токенов (children inline).
    """
    tables: dict[int, tuple[list[list], int]] = {}
    i = 0
    while i < len(tokens):
        if tokens[i].type != "table_open":
            i += 1
            continue
        start = i
        i += 1
        rows: list[list] = []
        row = None
        cell = None
        while tokens[i].type != "table_close":
            tok = tokens[i]
            if tok.type == "tr_open":
                row = []
            elif tok.type in ("th_open", "td_open"):
                cell = []
            elif tok.type == "inline" and cell is not None:
                cell.extend(tok.children or [])
            elif tok.type in ("th_close", "td_close"):
                row.append(cell if cell is not None else [])
                cell = None
            elif tok.type == "tr_close":
                if row is not None:
                    rows.append(row)
                row = None
            i += 1
        i += 1
        tables[start] = (rows, i)
    return tables


def soften_code(text: str) -> str:
    """Добавить точки переноса (ZWSP) в длинные фрагменты кода для таблиц."""
    if len(text) <= 16:
        return text
    return re.sub(r"([_./\\,(\-=:;])", "\\1" + ZERO_WIDTH, text)


def cell_layout_text(children) -> str:
    parts: list[str] = []
    for ch in children or []:
        if ch.type == "text":
            parts.append(ch.content)
        elif ch.type == "code_inline":
            parts.append(soften_code(ch.content))
        elif ch.type in ("softbreak", "hardbreak"):
            parts.append(" ")
    return "".join(parts)


def normalize_cell_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace(ZERO_WIDTH, "").replace("\xa0", " ")).strip()


# --------------------------------------------------------------------------
# Сборка документа
# --------------------------------------------------------------------------
class ReportBuilder:
    def __init__(
        self,
        tokens,
        tables,
        toc_pages: dict[str, int] | None = None,
        break_headings: set[str] | None = None,
    ):
        self.tokens = tokens
        self.tables = tables
        self.toc_pages = toc_pages or {}
        self.break_headings = break_headings or set()
        self.doc = Document()
        self.section = self.doc.sections[0]
        self.landscape = False
        self.text_width = PAGE_W - PORTRAIT["left"] - PORTRAIT["right"]
        self.start_content = True          # перед первым блоком содержимого — разрыв страницы
        self.section_just_started = False  # не ставить page_break_before сразу после секции
        self.after_table = False
        self.heading_entries: list[tuple[int, str]] = []  # (уровень 2/3, текст)
        self.tables_rendered = 0

    # ---- документ и стили -------------------------------------------------
    def setup(self) -> None:
        doc = self.doc
        sec = self.section
        sec.orientation = WD_ORIENT.PORTRAIT
        sec.page_width = Cm(PAGE_W)
        sec.page_height = Cm(PAGE_H)
        sec.left_margin = Cm(PORTRAIT["left"])
        sec.right_margin = Cm(PORTRAIT["right"])
        sec.top_margin = Cm(PORTRAIT["top"])
        sec.bottom_margin = Cm(PORTRAIT["bottom"])
        sec.header_distance = Cm(1.0)
        sec.footer_distance = Cm(1.0)
        sec.different_first_page_header_footer = True
        footer_p = sec.footer.paragraphs[0]
        footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        footer_p.paragraph_format.space_before = Pt(0)
        footer_p.paragraph_format.space_after = Pt(0)
        add_page_field(footer_p)
        sec.first_page_footer.paragraphs[0].text = ""

        # docDefaults: Times New Roman, 12 pt, ru-RU
        styles_el = doc.styles.element
        rpr_def = styles_el.find(qn("w:docDefaults")).find(qn("w:rPrDefault")).find(qn("w:rPr"))
        _set_rfonts(rpr_def, BODY_FONT)
        for tag in ("w:sz", "w:szCs"):
            el = rpr_def.find(qn(tag))
            if el is None:
                el = OxmlElement(tag)
                rpr_def.append(el)
            el.set(qn("w:val"), "24")
        lang = rpr_def.find(qn("w:lang"))
        if lang is None:
            lang = OxmlElement("w:lang")
            rpr_def.append(lang)
        lang.set(qn("w:val"), "ru-RU")

        normal = doc.styles["Normal"]
        style_font(normal, BODY_FONT, 12, bold=False, italic=False, color=BLACK)
        npf = normal.paragraph_format
        npf.space_before = Pt(0)
        npf.space_after = Pt(6)
        npf.line_spacing = 1.15

        h1 = doc.styles["Heading 1"]
        style_font(h1, BODY_FONT, 15, bold=True, color=BLACK)
        h1.paragraph_format.space_before = Pt(12)
        h1.paragraph_format.space_after = Pt(8)
        h1.paragraph_format.keep_with_next = True
        h1.paragraph_format.line_spacing = 1.1

        h2 = doc.styles["Heading 2"]
        style_font(h2, BODY_FONT, 13, bold=True, color=BLACK)
        h2.paragraph_format.space_before = Pt(14)
        h2.paragraph_format.space_after = Pt(5)
        h2.paragraph_format.keep_with_next = True
        h2.paragraph_format.line_spacing = 1.1

        h3 = doc.styles["Heading 3"]
        style_font(h3, BODY_FONT, 12, bold=True, color=BLACK)
        h3.paragraph_format.space_before = Pt(10)
        h3.paragraph_format.space_after = Pt(3)
        h3.paragraph_format.keep_with_next = True
        h3.paragraph_format.line_spacing = 1.1

    # ---- служебные блоки --------------------------------------------------
    def new_section(self, landscape: bool) -> None:
        sec = self.doc.add_section(WD_SECTION.NEW_PAGE)
        margins = LANDSCAPE if landscape else PORTRAIT
        if landscape:
            sec.orientation = WD_ORIENT.LANDSCAPE
            sec.page_width = Cm(PAGE_H)
            sec.page_height = Cm(PAGE_W)
        else:
            sec.orientation = WD_ORIENT.PORTRAIT
            sec.page_width = Cm(PAGE_W)
            sec.page_height = Cm(PAGE_H)
        sec.left_margin = Cm(margins["left"])
        sec.right_margin = Cm(margins["right"])
        sec.top_margin = Cm(margins["top"])
        sec.bottom_margin = Cm(margins["bottom"])
        sec.header_distance = Cm(1.0)
        sec.footer_distance = Cm(0.8 if landscape else 1.0)
        sec.different_first_page_header_footer = False
        sec.footer.is_linked_to_previous = True
        self.section = sec
        self.landscape = landscape
        # для альбома ширина страницы — PAGE_H (29.7)
        self.text_width = (PAGE_H if landscape else PAGE_W) - margins["left"] - margins["right"]
        self.section_just_started = True
        self.after_table = False

    def _break_before(self, paragraph, force: bool = False) -> None:
        if force:
            paragraph.paragraph_format.page_break_before = True
            return
        if self.section_just_started:
            return
        paragraph.paragraph_format.page_break_before = True

    def _end_block(self) -> None:
        self.section_just_started = False
        self.start_content = False

    # ---- титульный лист ---------------------------------------------------
    def cover(self, title: str, meta: dict[str, str]) -> None:
        doc = self.doc
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.first_line_indent = Cm(0)
        r = p.add_run("ПГНИУ · ИКНТ")
        set_run_font(r, BODY_FONT, 11, bold=True)

        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.first_line_indent = Cm(0)
        r = p.add_run("Учебный проект «Нейронные сети»")
        set_run_font(r, BODY_FONT, 11, bold=False)

        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(105)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        set_run_font(r, BODY_FONT, 20, bold=True)

        # Блок «Выполнил / Руководитель»
        left_cm = 8.0
        student_raw = meta.get("Студент", "")
        if "," in student_raw:
            student_name, student_rest = [s.strip() for s in student_raw.split(",", 1)]
        else:
            student_name, student_rest = student_raw, ""

        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(left_cm)
        p.paragraph_format.space_before = Pt(95)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.first_line_indent = Cm(0)
        r = p.add_run("Выполнил:")
        set_run_font(r, BODY_FONT, 11.5, bold=True)

        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(left_cm)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.first_line_indent = Cm(0)
        r = p.add_run(student_name)
        set_run_font(r, BODY_FONT, 11.5, bold=False)
        if student_rest:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(left_cm)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.first_line_indent = Cm(0)
            r = p.add_run(student_rest)
            set_run_font(r, BODY_FONT, 11.5, bold=False)

        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(left_cm)
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.first_line_indent = Cm(0)
        r = p.add_run("Руководитель:")
        set_run_font(r, BODY_FONT, 11.5, bold=True)

        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(left_cm)
        p.paragraph_format.right_indent = Cm(0.2)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.1
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(meta.get("Руководитель", ""))
        set_run_font(r, BODY_FONT, 11.5, bold=False)

        # Нижний блок: дата и версия
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(285)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.first_line_indent = Cm(0)
        r = p.add_run(meta.get("Дата отчёта", ""))
        set_run_font(r, BODY_FONT, 11.5, bold=False)

        if meta.get("Версия моделей"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.first_line_indent = Cm(0)
            r = p.add_run(f"Версия моделей: {meta['Версия моделей']}")
            set_run_font(r, BODY_FONT, 10.5, bold=False)

    # ---- оглавление -------------------------------------------------------
    def toc(self, entries: list[tuple[int, str]]) -> None:
        doc = self.doc
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.page_break_before = True
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(14)
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.keep_with_next = True
        r = p.add_run("СОДЕРЖАНИЕ")
        set_run_font(r, BODY_FONT, 15, bold=True)

        for level, text in entries:
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf.left_indent = Cm(0.0 if level == 2 else 0.6)
            pf.first_line_indent = Cm(0)
            pf.space_before = Pt(4 if level == 2 else 0)
            pf.space_after = Pt(1)
            pf.line_spacing = 1.05
            pf.tab_stops.add_tab_stop(Cm(self.text_width), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
            r = p.add_run(text)
            set_run_font(r, BODY_FONT, 11 if level == 2 else 10.5, bold=(level == 2))
            page = self.toc_pages.get(text)
            r = p.add_run("\t" + (str(page) if page else ""))
            set_run_font(r, BODY_FONT, 11 if level == 2 else 10.5, bold=(level == 2))

    # ---- inline-рендер ----------------------------------------------------
    def add_inline(
        self,
        paragraph,
        children,
        *,
        size: float = 12,
        code_size: float | None = None,
        force_bold: bool = False,
        soft_code: bool = False,
    ) -> None:
        if code_size is None:
            code_size = max(7.0, size - 1.5)
        bold = force_bold
        italic = False
        for ch in children or []:
            t = ch.type
            if t == "text":
                r = paragraph.add_run(ch.content)
                set_run_font(r, BODY_FONT, size, bold=bold, italic=italic)
            elif t == "code_inline":
                content = soften_code(ch.content) if soft_code else ch.content
                r = paragraph.add_run(content)
                set_run_font(r, CODE_FONT, code_size, bold=bold, italic=italic)
            elif t == "strong_open":
                bold = True
            elif t == "strong_close":
                bold = force_bold
            elif t == "em_open":
                italic = True
            elif t == "em_close":
                italic = False
            elif t == "softbreak":
                r = paragraph.add_run(" ")
                set_run_font(r, BODY_FONT, size, bold=bold, italic=italic)
            elif t == "hardbreak":
                paragraph.add_run().add_break()
            elif t == "image":
                r = paragraph.add_run(ch.content or "")
                set_run_font(r, BODY_FONT, size, bold=bold, italic=italic)

    # ---- абзацы и списки --------------------------------------------------
    def add_paragraph(self, children, *, next_is_table: bool = False) -> None:
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf.first_line_indent = Cm(1.0)
        pf.space_before = Pt(6) if self.after_table else Pt(0)
        pf.space_after = Pt(6)
        pf.line_spacing = 1.15
        pf.widow_control = True
        plain_len = len(inline_plain(children))
        if next_is_table and plain_len <= 220:
            pf.keep_with_next = True
        if self.start_content:
            self._break_before(p, force=True)
        self.add_inline(p, children, size=12, code_size=10)
        self.after_table = False
        self._end_block()

    def add_list_item_paragraph(self, children, marker: str | None, depth: int) -> None:
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        left_cm = 1.25 + 0.65 * depth
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf.space_before = Pt(6) if (self.after_table and marker) else Pt(0)
        pf.space_after = Pt(2.5)
        pf.line_spacing = 1.15
        pf.widow_control = True
        if marker is not None:
            set_hanging_indent(p, left_cm, 0.55)
            pf.tab_stops.add_tab_stop(Cm(left_cm), WD_TAB_ALIGNMENT.LEFT)
            r = p.add_run(marker + "\t")
            set_run_font(r, BODY_FONT, 12, bold=False)
        else:
            pf.left_indent = Cm(left_cm)
            pf.first_line_indent = Cm(0)
        self.add_inline(p, children, size=12, code_size=10)
        self.after_table = False
        self._end_block()

    def render_list(self, open_idx: int, depth: int = 0) -> int:
        tokens = self.tokens
        open_tok = tokens[open_idx]
        ordered = open_tok.type == "ordered_list_open"
        close_type = "ordered_list_close" if ordered else "bullet_list_close"
        start = int((open_tok.attrs or {}).get("start", 1) or 1)
        number = start
        j = open_idx + 1
        while j < len(tokens) and tokens[j].type != close_type:
            if tokens[j].type != "list_item_open":
                j += 1
                continue
            # находим конец элемента списка
            k = j + 1
            nested = 0
            while k < len(tokens):
                if tokens[k].type == "list_item_open":
                    nested += 1
                elif tokens[k].type == "list_item_close":
                    if nested == 0:
                        break
                    nested -= 1
                k += 1
            marker = f"{number}." if ordered else "•"
            first_para = True
            m = j + 1
            while m < k:
                tok = tokens[m]
                if tok.type == "paragraph_open":
                    children = tokens[m + 1].children if tokens[m + 1].type == "inline" else []
                    self.add_list_item_paragraph(children, marker if first_para else None, depth)
                    first_para = False
                    m += 3
                    continue
                if tok.type in ("bullet_list_open", "ordered_list_open"):
                    m = self.render_list(m, depth + 1)
                    continue
                if tok.type in ("fence", "code_block"):
                    self.render_code(tok.content)
                m += 1
            if ordered:
                number += 1
            j = k + 1
        return j + 1

    # ---- заголовки --------------------------------------------------------
    def add_heading(self, level: int, children, next_is_wide_table: bool) -> None:
        tokens = self.tokens
        text = inline_plain(children)
        style_name = {2: "Heading 1", 3: "Heading 2", 4: "Heading 3"}[level]
        sizes = {2: 15.0, 3: 13.0, 4: 12.0}
        size = sizes[level]

        # Широкую таблицу выводим на альбомной странице; заголовок переносим с ней.
        if next_is_wide_table and not self.landscape:
            self.new_section(landscape=True)

        p = self.doc.add_paragraph(style=style_name)
        pf = p.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.left_indent = Cm(0)
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.keep_with_next = True

        if (level == 2 and text != "Паспорт отчёта") or text in self.break_headings:
            self._break_before(p)
        if self.start_content:
            self._break_before(p, force=True)

        self.add_inline(p, children, size=size, code_size=size * 0.92, force_bold=True)
        # Явные отступы (на случай, если стиль переопределён)
        if level == 2:
            pf.space_before = Pt(12)
            pf.space_after = Pt(8)
        elif level == 3:
            pf.space_before = Pt(14)
            pf.space_after = Pt(5)
        else:
            pf.space_before = Pt(10)
            pf.space_after = Pt(3)

        self._end_block()
        self.after_table = False

    # ---- код --------------------------------------------------------------
    def render_code(self, content: str) -> None:
        lines = content.splitlines()
        if not lines:
            lines = [""]
        for idx, line in enumerate(lines):
            p = self.doc.add_paragraph()
            pf = p.paragraph_format
            pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf.left_indent = Cm(0.3)
            pf.right_indent = Cm(0.1)
            pf.first_line_indent = Cm(0)
            pf.space_before = Pt(6 if idx == 0 else 0)
            pf.space_after = Pt(8 if idx == len(lines) - 1 else 0)
            pf.line_spacing = 1.0
            pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
            pf.keep_together = True
            pf.keep_with_next = idx < len(lines) - 1 and len(lines) <= 60
            pf.widow_control = False
            set_paragraph_shading(p, CODE_FILL)
            r = p.add_run(line if line else " ")
            set_run_font(r, CODE_FONT, 8.5, bold=False, italic=False)
            for t_el in r._r.findall(qn("w:t")):
                t_el.set(qn("xml:space"), "preserve")
        self.after_table = False
        self._end_block()

    # ---- таблицы ----------------------------------------------------------
    def _table_widths(self, rows, ncols: int) -> tuple[list[float], float]:
        table_font = 8.0 if ncols >= 12 else 8.5
        code_font = max(6.8, table_font - 0.7)
        avail = self.text_width
        layout = [[cell_layout_text(cell) for cell in row] for row in rows]
        need: list[float] = []
        mins: list[float] = []
        for c in range(ncols):
            vals = [layout[r][c] for r in range(len(layout)) if c < len(layout[r])]
            max_len = max((len(v) for v in vals), default=1)
            need.append(max(4.0, min(max_len, 60.0)))
            max_seg = 1
            for v in vals:
                for seg in re.split(r"[\s\u200b]+", v):
                    if len(seg) > max_seg:
                        max_seg = len(seg)
            # Оценка ширины самого длинного неразрывного фрагмента
            min_w = max(1.15, max_seg * 0.168 + 0.40)
            mins.append(min(min_w, avail * 0.42))
        total_min = sum(mins)
        if total_min > avail:
            k = avail / total_min
            mins = [m * k for m in mins]
            total_min = avail
        remaining = avail - total_min
        weights = [n ** 1.25 for n in need]
        wsum = sum(weights)
        widths = [mins[c] + remaining * weights[c] / wsum for c in range(ncols)]
        # нормировка суммы точно на avail
        diff = avail - sum(widths)
        widths[-1] += diff
        return widths, table_font

    def render_table(self, rows: list[list], ncols: int) -> None:
        self.tables_rendered += 1
        wide = ncols >= LANDSCAPE_MIN_COLS
        if wide and not self.landscape:
            self.new_section(landscape=True)

        table_font = 8.0 if ncols >= 12 else 8.5
        code_font = max(6.8, table_font - 0.7)
        widths, _ = self._table_widths(rows, ncols)
        n_rows = len(rows)

        table = self.doc.add_table(rows=n_rows, cols=ncols)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False

        tbl = table._tbl
        tblpr = tbl.tblPr
        total_twips = int(round(sum(widths) / 2.54 * 1440))
        tbl_w = OxmlElement("w:tblW")
        tbl_w.set(qn("w:w"), str(total_twips))
        tbl_w.set(qn("w:type"), "dxa")
        old_w = tblpr.find(qn("w:tblW"))
        if old_w is not None:
            tblpr.remove(old_w)
        tblpr.append(tbl_w)

        borders = OxmlElement("w:tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            el = OxmlElement(f"w:{side}")
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), "4")
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), TABLE_BORDER)
            borders.append(el)
        tblpr.append(borders)

        cell_mar = OxmlElement("w:tblCellMar")
        for side, tw in (("top", 35), ("left", 75), ("bottom", 35), ("right", 75)):
            el = OxmlElement(f"w:{side}")
            el.set(qn("w:w"), str(tw))
            el.set(qn("w:type"), "dxa")
            cell_mar.append(el)
        tblpr.append(cell_mar)

        layout_el = OxmlElement("w:tblLayout")
        layout_el.set(qn("w:type"), "fixed")
        tblpr.append(layout_el)
        reorder_tblpr(tblpr)

        # Ширины столбцов (сетка + ячейки)
        grid_cols = tbl.tblGrid.gridCol_lst
        for gc, w_cm in zip(grid_cols, widths):
            gc.set(qn("w:w"), str(int(round(w_cm / 2.54 * 1440))))
        for r_idx, row in enumerate(table.rows):
            for c_idx, cell in enumerate(row.cells):
                cell.width = Cm(widths[c_idx])

        # Выравнивание значений: короткие (числовые) столбцы — по центру
        center_cols: list[bool] = []
        for c in range(ncols):
            vals = [inline_plain(row[c]) if c < len(row) else "" for row in rows[1:]]
            center_cols.append(bool(vals) and all(len(v) <= 12 for v in vals))

        for r_idx, row_cells in enumerate(rows):
            row = table.rows[r_idx]
            trpr = row._tr.get_or_add_trPr()
            trpr.append(OxmlElement("w:cantSplit"))
            if r_idx == 0:
                th = OxmlElement("w:tblHeader")
                th.set(qn("w:val"), "true")
                trpr.append(th)
            for c_idx in range(ncols):
                cell = row.cells[c_idx]
                children = row_cells[c_idx] if c_idx < len(row_cells) else []
                p = cell.paragraphs[0]
                pf = p.paragraph_format
                pf.space_before = Pt(0)
                pf.space_after = Pt(0)
                pf.line_spacing = 1.0
                pf.first_line_indent = Cm(0)
                pf.alignment = (
                    WD_ALIGN_PARAGRAPH.CENTER
                    if r_idx == 0 or center_cols[c_idx]
                    else WD_ALIGN_PARAGRAPH.LEFT
                )
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                if r_idx == 0:
                    set_cell_shading(cell, TABLE_HEADER_FILL)
                elif r_idx % 2 == 0:
                    set_cell_shading(cell, TABLE_BAND_FILL)
                if children:
                    self.add_inline(
                        p,
                        children,
                        size=table_font,
                        code_size=code_font,
                        force_bold=(r_idx == 0),
                        soft_code=True,
                    )

        self.after_table = True
        self._end_block()

        if wide:
            self.new_section(landscape=False)

    # ---- основное содержимое ---------------------------------------------
    def render_content(self, start_idx: int) -> None:
        tokens = self.tokens
        i = start_idx
        while i < len(tokens):
            tok = tokens[i]
            t = tok.type
            if t == "heading_open":
                level = int(tok.tag[1])
                children = tokens[i + 1].children or []
                if level == 1:
                    # H1 уже на титульном листе
                    i += 3
                    continue
                next_idx = i + 3
                next_wide = (
                    next_idx < len(tokens)
                    and tokens[next_idx].type == "table_open"
                    and next_idx in self.tables
                    and len(self.tables[next_idx][0][0]) >= LANDSCAPE_MIN_COLS
                )
                self.add_heading(level, children, next_wide)
                i += 3
                continue
            if t == "paragraph_open":
                children = tokens[i + 1].children if tokens[i + 1].type == "inline" else []
                next_idx = i + 3
                next_is_table = next_idx < len(tokens) and tokens[next_idx].type == "table_open"
                self.add_paragraph(children, next_is_table=next_is_table)
                i += 3
                continue
            if t == "table_open":
                rows, after_idx = self.tables[i]
                ncols = max(len(r) for r in rows)
                # выравниваем строки по числу столбцов
                if any(len(r) != ncols for r in rows):
                    rows = [r + [[] for _ in range(ncols - len(r))] for r in rows]
                self.render_table(rows, ncols)
                i = after_idx
                continue
            if t in ("bullet_list_open", "ordered_list_open"):
                i = self.render_list(i, depth=0)
                if self.start_content:
                    self.start_content = False
                continue
            if t in ("fence", "code_block"):
                self.render_code(tok.content)
                i += 1
                continue
            if t == "hr":
                # горизонтальные линии в отчёте стоят перед H2; их роль
                # выполняет разрыв страницы перед разделом.
                i += 1
                continue
            i += 1

    def finalize(self) -> None:
        # Секционные разрывы в python-docx — пустые абзацы; делаем их
        # минимальной высоты, чтобы не появлялись пустые страницы.
        for p_el in self.doc.element.body.findall(qn("w:p")):
            ppr = p_el.find(qn("w:pPr"))
            if ppr is None:
                continue
            sect = ppr.find(qn("w:sectPr"))
            if sect is None:
                continue
            sp = OxmlElement("w:spacing")
            sp.set(qn("w:before"), "0")
            sp.set(qn("w:after"), "0")
            sp.set(qn("w:line"), "20")
            sp.set(qn("w:lineRule"), "exact")
            sect.addprevious(sp)
            rpr = OxmlElement("w:rPr")
            sz = OxmlElement("w:sz")
            sz.set(qn("w:val"), "2")
            rpr.append(sz)
            szcs = OxmlElement("w:szCs")
            szcs.set(qn("w:val"), "2")
            rpr.append(szcs)
            sect.addprevious(rpr)
        self.doc.save(DOCX_PATH)


# --------------------------------------------------------------------------
# Сборка и проверка
# --------------------------------------------------------------------------
def build_docx(
    toc_pages: dict[str, int] | None = None,
    break_headings: set[str] | None = None,
) -> dict:
    md_text = MD_PATH.read_text(encoding="utf-8")
    tokens = parse_tokens(md_text)
    tables = parse_tables(tokens)

    # Заголовок H1
    title = ""
    start_idx = 0
    for idx, tok in enumerate(tokens):
        if tok.type == "heading_open" and tok.tag == "h1":
            title = inline_plain(tokens[idx + 1].children or [])
            start_idx = idx + 3
            break
    if not title:
        raise RuntimeError("В отчёте не найден заголовок H1")

    # Оглавление: все H2 и H3; для контроля «висячих» заголовков — H2–H4
    toc_entries: list[tuple[int, str]] = []
    all_headings: list[str] = []
    for idx, tok in enumerate(tokens):
        if tok.type == "heading_open" and tok.tag in ("h2", "h3", "h4"):
            level = int(tok.tag[1])
            text = inline_plain(tokens[idx + 1].children or [])
            all_headings.append(text)
            if level in (2, 3):
                toc_entries.append((level, text))

    # Метаданные с титульного листа (первая таблица «Паспорт отчёта»)
    first_table_idx = min(tables)
    meta_rows = tables[first_table_idx][0]
    meta: dict[str, str] = {}
    for row in meta_rows[1:]:
        if len(row) >= 2:
            key = inline_plain(row[0])
            meta[key] = inline_plain(row[1])

    builder = ReportBuilder(
        tokens, tables, toc_pages=toc_pages, break_headings=break_headings
    )
    builder.setup()
    builder.cover(title, meta)
    builder.toc(toc_entries)
    builder.render_content(start_idx)

    student = meta.get("Студент", "")
    author = student.split(",", 1)[0].strip() if student else ""
    cp = builder.doc.core_properties
    cp.title = title
    cp.subject = "Отчёт о разработке MVP по трём техническим заданиям"
    cp.author = author
    cp.last_modified_by = author
    cp.keywords = "MVP; прогноз давления; номенклатуры; OCR; отчёт"
    cp.comments = ""
    builder.finalize()

    # Проверка целостности таблиц: все ячейки совпадают с markdown
    check_doc = Document(DOCX_PATH)
    if len(check_doc.tables) != len(tables):
        raise AssertionError(f"Таблиц в DOCX {len(check_doc.tables)}, в markdown {len(tables)}")
    for t_num, (table_open_idx, (exp_rows, _)) in enumerate(sorted(tables.items()), 1):
        table = check_doc.tables[t_num - 1]
        if len(table.rows) != len(exp_rows):
            raise AssertionError(f"Таблица {t_num}: строк {len(table.rows)} != {len(exp_rows)}")
        for r_idx, (row, exp_row) in enumerate(zip(table.rows, exp_rows)):
            for c_idx, cell in enumerate(row.cells):
                exp_text = normalize_cell_text(inline_plain(exp_row[c_idx]))
                got_text = normalize_cell_text(cell.text)
                if got_text != exp_text:
                    raise AssertionError(
                        f"Таблица {t_num}, строка {r_idx}, столбец {c_idx}:\n"
                        f"  DOCX: {got_text!r}\n  MD:   {exp_text!r}"
                    )

    return {
        "title": title,
        "meta": meta,
        "toc_entries": toc_entries,
        "all_headings": all_headings,
        "tables": len(tables),
        "headings": len(toc_entries),
        "paragraphs": len(check_doc.paragraphs),
    }


def find_wordcraft() -> str:
    candidates = [
        os.environ.get("WORDCRAFT_CLI"),
        shutil.which("wordcraft-cli"),
        r"C:\Program Files\WordCraft\wordcraft-cli.exe",
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return str(cand)
    raise FileNotFoundError(
        "wordcraft-cli не найден. Укажите путь в переменной WORDCRAFT_CLI."
    )


def convert_to_pdf(docx_path: Path, pdf_path: Path) -> None:
    wc = find_wordcraft()
    if pdf_path.exists():
        pdf_path.unlink()
    proc = subprocess.run(
        [wc, "convert", str(docx_path), str(pdf_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    if proc.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(
            f"WordCraft не смог собрать PDF (код {proc.returncode}):\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
        )


def norm_for_search(text: str) -> str:
    text = text.replace(ZERO_WIDTH, "").replace("\xa0", " ").lower()
    return re.sub(r"\s+", "", text)


def compute_toc_pages(pdf_path: Path, entries: list[tuple[int, str]]) -> dict[str, int]:
    reader = PdfReader(str(pdf_path))
    pages = [(page.extract_text() or "") for page in reader.pages]
    norm_pages = [norm_for_search(t) for t in pages]

    # Начало содержимого — страница с абзацем «Объект отчёта»
    start_marker = norm_for_search("Объект отчёта:")
    start_page = None
    for idx, text in enumerate(norm_pages):
        if start_marker in text:
            start_page = idx
            break
    if start_page is None:
        start_page = 0

    mapping: dict[str, int] = {}
    cur = start_page
    for _level, heading in entries:
        target = norm_for_search(heading)
        found = None
        for p_idx in range(cur, len(norm_pages)):
            if target in norm_pages[p_idx]:
                found = p_idx
                break
        if found is None:
            raise RuntimeError(f"Не найден заголовок в PDF: {heading!r}")
        mapping[heading] = found + 1  # нумерация страниц PDF с 1
        cur = found
    if list(mapping.values()) != sorted(mapping.values()):
        raise RuntimeError(f"Нарушен порядок заголовков в оглавлении: {mapping}")
    return mapping


def find_orphan_headings(pdf_path: Path, headings: list[str]) -> set[str]:
    """Заголовки, оказавшиеся последней строкой страницы (висячий заголовок)."""
    reader = PdfReader(str(pdf_path))
    by_norm = {norm_for_search(h): h for h in headings}
    found: set[str] = set()
    for page in reader.pages:
        lines = [ln.strip() for ln in (page.extract_text() or "").splitlines()]
        lines = [ln for ln in lines if ln and not re.fullmatch(r"\d+", ln)]
        if not lines:
            continue
        key = norm_for_search(lines[-1])
        if key in by_norm:
            found.add(by_norm[key])
    return found


def main() -> int:
    tmpdir = Path(tempfile.mkdtemp(prefix="neiron_report_"))
    try:
        toc_pages: dict[str, int] = {}
        break_headings: set[str] = set()
        final_info = None
        tmp_docx = tmpdir / "report.docx"
        tmp_pdf = tmpdir / "report.pdf"

        # Строим во временный файл, затем копируем в reports/
        def build_to_tmp(pages: dict[str, int], forced: set[str]) -> dict:
            global DOCX_PATH
            saved_path = DOCX_PATH
            DOCX_PATH = tmp_docx
            try:
                return build_docx(pages, forced)
            finally:
                DOCX_PATH = saved_path

        for iteration in range(1, 7):
            info = build_to_tmp(toc_pages, break_headings)
            convert_to_pdf(tmp_docx, tmp_pdf)
            new_map = compute_toc_pages(tmp_pdf, info["toc_entries"])
            new_forced = break_headings | find_orphan_headings(tmp_pdf, info["all_headings"])
            if iteration > 1 and new_map == toc_pages and new_forced == break_headings:
                final_info = info
                shutil.copyfile(tmp_docx, DOCX_PATH)
                shutil.copyfile(tmp_pdf, PDF_PATH)
                print(f"Итерация {iteration}: вёрстка и оглавление стабильны.")
                break
            if new_forced != break_headings:
                added = sorted(new_forced - break_headings)
                print("Висячие заголовки перенесены на новую страницу: " + "; ".join(added))
            toc_pages = new_map
            break_headings = new_forced
        else:
            raise RuntimeError("Не удалось стабилизировать вёрстку за 6 итераций")

        reader = PdfReader(str(PDF_PATH))
        pages_count = len(reader.pages)
        assert final_info is not None
        print(f"DOCX: {DOCX_PATH} ({DOCX_PATH.stat().st_size / 1024:.1f} КБ)")
        print(f"PDF:  {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.1f} КБ, страниц: {pages_count})")
        print(
            f"Таблиц: {final_info['tables']}, заголовков в оглавлении: {final_info['headings']}, "
            f"абзацев в DOCX: {final_info['paragraphs']}"
        )
        print(
            "Титульный лист: "
            f"{final_info['meta'].get('Студент', '—')} | {final_info['meta'].get('Дата отчёта', '—')}"
        )
        return 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
