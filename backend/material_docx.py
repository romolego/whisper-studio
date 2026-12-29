"""Render editable Word documents from the Markdown used in project materials."""
from __future__ import annotations

import io
import re

import mistune
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor


_parse = mistune.create_markdown(renderer="ast", plugins=["table", "strikethrough", "task_lists", "url"])
_xml_controls = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
_font = "Times New Roman"


def _element(name, **attrs):
    element = OxmlElement(f"w:{name}")
    for key, value in attrs.items():
        element.set(qn(f"w:{key}"), str(value))
    return element


def _style_font(style, size, *, bold=False, family=_font):
    style.font.name = family
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor(0, 0, 0)
    style.font.bold = bold
    style.font.italic = False
    fonts = style.element.get_or_add_rPr().rFonts
    for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme", "csTheme"):
        fonts.attrib.pop(qn(f"w:{attr}"), None)
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn(f"w:{attr}"), family)


def _document():
    document = Document()
    section = document.sections[0]
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = section.bottom_margin = Mm(22)
    section.left_margin = section.right_margin = Mm(22)

    normal = document.styles["Normal"]
    _style_font(normal, 12)
    normal.paragraph_format.line_spacing = 1.1
    normal.paragraph_format.space_after = Pt(6)
    for name, size in [("Title", 18), *[(f"Heading {i}", size) for i, size in enumerate((15, 13, 12, 12, 12, 12), 1)]]:
        style = document.styles[name]
        _style_font(style, size, bold=True)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(10)
        style.paragraph_format.space_after = Pt(6)
        properties = style.element.get_or_add_pPr()
        border = properties.find(qn("w:pBdr"))
        if border is not None:
            properties.remove(border)

    code = document.styles.add_style("Material Code", WD_STYLE_TYPE.PARAGRAPH)
    code.base_style = normal
    _style_font(code, 10, family="Consolas")
    return document


def _inline(paragraph, tokens, styles=(), hyperlink=None):
    for token in tokens:
        kind = token["type"]
        if kind in {"strong", "emphasis", "strikethrough"}:
            _inline(paragraph, token["children"], (*styles, kind), hyperlink)
        elif kind == "link":
            url = token["attrs"]["url"]
            if url.lower().startswith(("http://", "https://", "mailto:")):
                relation = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
                link = _element("hyperlink")
                link.set(qn("r:id"), relation)
                paragraph._p.append(link)
                _inline(paragraph, token["children"], (*styles, "link"), link)
            else:
                _inline(paragraph, token["children"], styles, hyperlink)
        elif "children" in token:
            _inline(paragraph, token["children"], styles, hyperlink)
        else:
            run = paragraph.add_run("\n" if kind in {"linebreak", "softbreak"} else token.get("raw", ""))
            if "strong" in styles:
                run.bold = True
            if "emphasis" in styles:
                run.italic = True
            if "strikethrough" in styles:
                run.font.strike = True
            if "link" in styles:
                run.underline = True
                run.font.color.rgb = RGBColor(0, 0, 0)
            if kind == "codespan":
                run.font.name = "Consolas"
            if hyperlink is not None:
                hyperlink.append(run._r)


def _numbering(document, ordered, indent, start):
    numbering = document.part.numbering_part.element
    abstract_id = max(int(item.get(qn("w:abstractNumId")))
                      for item in numbering.findall(qn("w:abstractNum"))) + 1
    abstract = _element("abstractNum", abstractNumId=abstract_id)
    abstract.append(_element("multiLevelType", val="singleLevel"))
    level = _element("lvl", ilvl=0)
    level.append(_element("start", val=start))
    level.append(_element("numFmt", val="decimal" if ordered else "bullet"))
    level.append(_element("lvlText", val="%1." if ordered else "•"))
    level.append(_element("lvlJc", val="left"))
    ppr = _element("pPr")
    ppr.append(_element("ind", left=indent * 57, hanging=285))
    level.append(ppr)
    abstract.append(level)
    numbering.insert_element_before(abstract, "w:num")
    return numbering.add_num(abstract_id).numId


def _list(document, token, indent):
    indent += 8
    attrs = token["attrs"]
    number = _numbering(document, attrs["ordered"], indent, attrs.get("start", 1))
    for item in token["children"]:
        blocks = item["children"]
        first = blocks[0] if blocks and blocks[0]["type"] in {"paragraph", "block_text"} else None
        paragraph = document.add_paragraph()
        properties = paragraph._p.get_or_add_pPr().get_or_add_numPr()
        properties.get_or_add_ilvl().val = 0
        properties.get_or_add_numId().val = number
        if token["tight"]:
            paragraph.paragraph_format.space_after = Pt(2)
        if item["type"] == "task_list_item":
            paragraph.add_run("[x] " if item["attrs"]["checked"] else "[ ] ")
        if first:
            _inline(paragraph, first["children"])
        _blocks(document, blocks[1:] if first else blocks, indent)


def _table(document, token):
    head, body = token["children"]
    table = document.add_table(rows=0, cols=len(head["children"]))
    table.style = "Table Grid"
    alignment = {"center": WD_ALIGN_PARAGRAPH.CENTER, "right": WD_ALIGN_PARAGRAPH.RIGHT}
    for index, values in enumerate([head["children"], *(row["children"] for row in body["children"])]):
        row = table.add_row()
        if index == 0:
            row._tr.get_or_add_trPr().append(_element("tblHeader"))
        for cell, value in zip(row.cells, values):
            paragraph = cell.paragraphs[0]
            paragraph.alignment = alignment.get(value["attrs"]["align"])
            paragraph.paragraph_format.space_after = Pt(3)
            paragraph.paragraph_format.space_before = Pt(3)
            _inline(paragraph, value["children"], ("strong",) if index == 0 else ())


def _blocks(document, tokens, indent=0):
    for token in tokens:
        kind = token["type"]
        if kind == "list":
            _list(document, token, indent)
        elif kind == "table":
            _table(document, token)
        elif kind == "block_quote":
            _blocks(document, token["children"], indent + 8)
        elif kind != "blank_line":
            style = f"Heading {token['attrs']['level']}" if kind == "heading" else None
            if kind == "block_code":
                style = "Material Code"
            paragraph = document.add_paragraph(style=style)
            if indent:
                paragraph.paragraph_format.left_indent = Mm(indent)
            if kind == "thematic_break":
                border = _element("pBdr")
                border.append(_element("bottom", val="single", sz=4, color="B4B4B4"))
                paragraph._p.get_or_add_pPr().append(border)
            elif "children" in token:
                _inline(paragraph, token["children"])
            else:
                paragraph.add_run(token.get("raw", "").rstrip("\n"))


def render_docx(text: str, title: str | None = None, *, markdown: bool = True) -> bytes:
    document = _document()
    if title:
        document.add_heading(_xml_controls.sub("", title), level=0)
    clean = _xml_controls.sub("", text)
    if markdown:
        _blocks(document, _parse(clean))
    else:
        for line in clean.splitlines():
            if line.startswith("## "):
                document.add_heading(line[3:], level=1)
            elif line.strip():
                document.add_paragraph(line)
    output = io.BytesIO()
    document.save(output)
    return output.getvalue()
