"""Generate the formatted graduation-project task book (.docx) from Markdown.

Source : docs/毕业设计任务书.md
Output : docs/毕业设计任务书.docx

Run from anywhere:
    backend/.venv/Scripts/python.exe backend/scripts/make_taskbook.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[2]
MD_PATH = ROOT / "docs" / "毕业设计任务书.md"
DOCX_PATH = ROOT / "docs" / "毕业设计任务书.docx"

BODY_FONT = "宋体"
HEADING_FONT = "黑体"
BODY_SIZE = 12

SCHEDULE_DATES = [
    "2026.10.06–10.12",
    "2026.10.13–10.19",
    "2026.10.20–10.26",
    "2026.10.27–11.02",
    "2026.11.03–11.09",
    "2026.11.10–11.16",
    "2026.11.17–11.23",
    "2026.11.24–11.30",
]

SIGNATURE_LABELS = ("指导教师签字", "审核人签字")
SIGNATURE_TEXT = "{label}：____________________    日期：____________________"


# --------------------------------------------------------------------------
# Markdown parsing
# --------------------------------------------------------------------------
def split_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def is_separator(cells: list[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def clean_inline(text: str) -> str:
    """Strip Markdown emphasis and escaped underscores from inline text."""
    text = text.replace("**", "")
    text = text.replace("\\_", "_")
    text = re.sub(r"_{4,}", "", text)  # leftover ****\_\_**** blanks, if any
    return text.strip()


def normalize_signature(text: str) -> str | None:
    for label in SIGNATURE_LABELS:
        if text.startswith(label):
            return SIGNATURE_TEXT.format(label=label)
    return None


def parse_markdown(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8").splitlines()

    title = ""
    info_rows: list[list[str]] = []
    sections: list[dict] = []
    current: dict | None = None

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# "):
            title = clean_inline(line[2:])
            continue
        if line.startswith("## "):
            current = {"heading": clean_inline(line[3:]), "lines": []}
            sections.append(current)
            continue
        if current is None:
            if line.startswith("|"):
                cells = split_table_row(line)
                if not is_separator(cells):
                    info_rows.append(cells)
            continue
        current["lines"].append(line)

    if not title:
        raise ValueError(f"No document title found in {path}")
    if not info_rows:
        raise ValueError(f"No metadata table found in {path}")

    # First info-table row is the "项目 | 内容" header.
    info_pairs = [(row[0], row[1]) for row in info_rows[1:] if len(row) >= 2]

    return {"title": title, "info": info_pairs, "sections": sections}


# --------------------------------------------------------------------------
# docx helpers
# --------------------------------------------------------------------------
def set_run_font(run, name: str = BODY_FONT, size: int = BODY_SIZE, bold: bool = False) -> None:
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    rpr = run._element.get_or_add_rPr()
    rpr.get_or_add_rFonts().set(qn("w:eastAsia"), name)


def set_first_line_chars(paragraph, chars: int = 2) -> None:
    """Use Word's character-based indent so 2 chars == 2 full-width chars."""
    paragraph.paragraph_format.first_line_indent = Pt(BODY_SIZE * chars)
    ind = paragraph._p.pPr.ind
    ind.set(qn("w:firstLineChars"), str(chars * 100))


def setup_page(document: Document) -> None:
    section = document.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.54)
    section.right_margin = Cm(2.54)

    normal = document.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(BODY_SIZE)
    normal.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), BODY_FONT)


def add_title(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(18)
    paragraph.paragraph_format.line_spacing = 1.5
    set_run_font(paragraph.add_run(text), HEADING_FONT, 16, bold=True)


def add_heading(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(12)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.5
    paragraph.paragraph_format.keep_with_next = True
    set_run_font(paragraph.add_run(text), HEADING_FONT, 14)


def add_body(document: Document, text: str, indent: bool = True, space_before: int = 0) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(space_before)
    fmt.space_after = Pt(0)
    fmt.line_spacing = 1.5
    if indent:
        set_first_line_chars(paragraph, 2)
    set_run_font(paragraph.add_run(text))


def style_cell(cell, text: str, bold: bool = False, align=WD_ALIGN_PARAGRAPH.LEFT) -> None:
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    paragraph = cell.paragraphs[0]
    paragraph.alignment = align
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(3)
    fmt.space_after = Pt(3)
    fmt.line_spacing = 1.0
    set_run_font(paragraph.add_run(text), BODY_FONT, BODY_SIZE, bold=bold)


def build_info_table(document: Document, pairs: list[tuple[str, str]]) -> None:
    table = document.add_table(rows=len(pairs), cols=2)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    widths = (Cm(4.2), Cm(11.2))
    for column, width in zip(table.columns, widths):
        column.width = width

    for row_index, (label, value) in enumerate(pairs):
        row = table.rows[row_index]
        left, right = row.cells
        left.width = widths[0]
        right.width = widths[1]
        style_cell(left, label, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
        style_cell(right, clean_inline(value), align=WD_ALIGN_PARAGRAPH.LEFT)


def build_schedule_table(document: Document, lines: list[str]) -> None:
    rows = []
    for line in lines:
        if not line.startswith("|"):
            continue
        cells = split_table_row(line)
        if is_separator(cells):
            continue
        rows.append(cells)

    if len(rows) < 2 or len(rows[0]) < 3:
        raise ValueError("Progress table is missing or malformed")

    header = rows[0][:3]
    data = rows[1:]
    if len(data) != len(SCHEDULE_DATES):
        raise ValueError(
            f"Expected {len(SCHEDULE_DATES)} progress rows, found {len(data)}"
        )

    table = document.add_table(rows=len(data) + 1, cols=3)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    widths = (Cm(2.6), Cm(4.4), Cm(8.4))
    for column, width in zip(table.columns, widths):
        column.width = width

    header_row = table.rows[0]
    for index, cell in enumerate(header_row.cells):
        cell.width = widths[index]
        style_cell(cell, header[index], bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)

    for index, (source_row, date_text) in enumerate(zip(data, SCHEDULE_DATES), start=1):
        stage, content = source_row[0], source_row[2]
        cells = table.rows[index].cells
        values = (
            (clean_inline(stage), WD_ALIGN_PARAGRAPH.CENTER),
            (date_text, WD_ALIGN_PARAGRAPH.CENTER),
            (clean_inline(content), WD_ALIGN_PARAGRAPH.LEFT),
        )
        for column, (value, align) in enumerate(values):
            cells[column].width = widths[column]
            style_cell(cells[column], value, align=align)


def section_kind(heading: str) -> str:
    if "进度安排" in heading:
        return "schedule"
    if "参考文献" in heading:
        return "references"
    return "body"


def build_document(parsed: dict, output: Path) -> None:
    document = Document()
    setup_page(document)
    add_title(document, parsed["title"])
    build_info_table(document, parsed["info"])

    for section in parsed["sections"]:
        heading = section["heading"]
        lines = section["lines"]
        kind = section_kind(heading)

        add_heading(document, heading)

        if kind == "schedule":
            build_schedule_table(document, lines)
            continue

        for line in lines:
            signature = normalize_signature(line)
            if signature is not None:
                add_body(document, signature, indent=False, space_before=18)
            elif kind == "references":
                add_body(document, clean_inline(line), indent=False)
            else:
                add_body(document, clean_inline(line), indent=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output)


# --------------------------------------------------------------------------
# verification
# --------------------------------------------------------------------------
MARKER_PATTERN = re.compile(r"^(#|\|)|\*\*|\\_|【填写】")


def verify(path: Path) -> bool:
    document = Document(path)
    paragraph_texts = [p.text for p in document.paragraphs]
    cell_texts = [
        cell.text
        for table in document.tables
        for row in table.rows
        for cell in row.cells
    ]
    all_texts = paragraph_texts + cell_texts
    leftovers = [text for text in all_texts if MARKER_PATTERN.search(text)]

    print(f"file        : {path}")
    print(f"paragraphs  : {len(document.paragraphs)}")
    print(f"tables      : {len(document.tables)}")
    print(f"table cells : {len(cell_texts)}")
    print(f"headings    : {sum(1 for p in document.paragraphs if p.runs and p.runs[0].font.size == Pt(14))}")
    print(f"markdown    : {'FOUND -> ' + repr(leftovers[:5]) if leftovers else 'none'}")

    if len(document.tables) < 2:
        print("FAIL: expected at least 2 tables", file=sys.stderr)
        return False
    if leftovers:
        print("FAIL: Markdown markers remain", file=sys.stderr)
        return False
    return True


def main() -> int:
    parsed = parse_markdown(MD_PATH)
    build_document(parsed, DOCX_PATH)
    return 0 if verify(DOCX_PATH) else 1


if __name__ == "__main__":
    sys.exit(main())
