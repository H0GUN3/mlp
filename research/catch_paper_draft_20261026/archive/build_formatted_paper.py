"""Build an editable ODT from the CATCH manuscript; LibreOffice exports the PDF."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
from PIL import Image


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "PAPER_FIVE_PAGE_DRAFT_V4.md"
OUTPUT = ROOT / "CATCH_PAPER_V4.odt"
NS = {
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "style": "urn:oasis:names:tc:opendocument:xmlns:style:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "draw": "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0",
    "fo": "urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0",
    "xlink": "http://www.w3.org/1999/xlink",
    "svg": "urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0",
    "manifest": "urn:oasis:names:tc:opendocument:xmlns:manifest:1.0",
    "dc": "http://purl.org/dc/elements/1.1/",
    "meta": "urn:oasis:names:tc:opendocument:xmlns:meta:1.0",
}
for prefix, uri in NS.items():
    ET.register_namespace(prefix, uri)


def q(name):
    prefix, local = name.split(":")
    return f"{{{NS[prefix]}}}{local}"


def node(parent, tag, attrs=None, text=None):
    element = ET.SubElement(parent, q(tag), {q(k): str(v) for k, v in (attrs or {}).items()})
    element.text = text
    return element


def xml(root):
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def blocks(source):
    """The manuscript uses headings, paragraphs, tables, images and display math."""
    result = []
    lines = source.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line == r"\[":
            end = i + 1
            while end < len(lines) and lines[end].strip() != r"\]":
                end += 1
            if end == len(lines):
                raise ValueError("Unclosed display equation")
            result.append(("math", " ".join(x.strip() for x in lines[i + 1:end])))
            i = end + 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = lines[i].strip()
                if not re.fullmatch(r"[|:\s-]+", row):
                    rows.append([c.strip() for c in row.strip("|").split("|")])
                i += 1
            if not rows or not all(len(r) == len(rows[0]) for r in rows):
                raise ValueError("Inconsistent table columns")
            result.append(("table", rows))
            continue
        if line.startswith("#"):
            result.append(("heading", (len(line) - len(line.lstrip("#")), line.lstrip("# "))))
        elif line.startswith("!["):
            match = re.fullmatch(r"!\[([^]]*)\]\(([^)]+)\)", line)
            if not match:
                raise ValueError(f"Invalid image: {line}")
            result.append(("image", match.groups()))
        else:
            paragraph = [line]
            while i + 1 < len(lines) and lines[i + 1].strip():
                if lines[i + 1].startswith(("#", "|", "![")) or lines[i + 1].strip() == r"\[":
                    break
                i += 1
                paragraph.append(lines[i].strip())
            result.append(("paragraph", " ".join(paragraph)))
        i += 1
    return result


def make_document(source):
    tokens = blocks(source)
    assert len([b for b in tokens if b[0] == "math"]) == 2
    assert len(re.findall(r"^\[\d+\] ", source, re.M)) == 9
    assert not re.search(r"재현성 기록|REPRODUCIBILITY|mlp_head|get_r|get_i|ircom|detect_label|TODO|TBD", source)
    styles = ET.Element(q("office:document-styles"), {q("office:version"): "1.3"})
    fonts = node(styles, "office:font-face-decls")
    node(fonts, "style:font-face", {"style:name": "Serif", "svg:font-family": "'Noto Serif CJK KR'"})
    node(fonts, "style:font-face", {"style:name": "Sans", "svg:font-family": "'Noto Sans CJK KR'"})
    node(fonts, "style:font-face", {"style:name": "LatinSerif", "svg:font-family": "'Liberation Serif'"})
    node(fonts, "style:font-face", {"style:name": "LatinSans", "svg:font-family": "'Liberation Sans'"})
    common = node(styles, "office:styles")
    default = node(common, "style:default-style", {"style:family": "paragraph"})
    node(default, "style:paragraph-properties", {
        "fo:line-height": "100%", "style:line-height-at-least": "15pt",
        "fo:margin-top": "0mm", "fo:margin-bottom": "1.6mm",
        "fo:orphans": "2", "fo:widows": "2", "fo:text-align": "justify",
    })
    node(default, "style:text-properties", {
        "style:font-name": "LatinSerif", "style:font-name-asian": "Serif",
        "fo:font-size": "9.5pt", "style:font-size-asian": "9.5pt",
        "fo:language": "en", "fo:country": "US", "style:language-asian": "ko",
        "style:country-asian": "KR",
    })

    def paragraph_style(name, size=9.5, align="justify", before=0, after=1.6,
                        indent=0, sans=False, bold=False, keep=False, extra=None, master=None):
        attrs = {"style:name": name, "style:family": "paragraph"}
        if master:
            attrs["style:master-page-name"] = master
        st = node(common, "style:style", attrs)
        pp = {"fo:text-align": align, "fo:margin-top": f"{before}mm",
              "fo:margin-bottom": f"{after}mm", "fo:text-indent": f"{indent}mm",
              "fo:keep-with-next": "always" if keep else "auto"}
        pp.update(extra or {})
        node(st, "style:paragraph-properties", pp)
        node(st, "style:text-properties", {
            "fo:font-size": f"{size}pt", "style:font-size-asian": f"{size}pt",
            "style:font-name": "LatinSans" if sans else "LatinSerif",
            "style:font-name-asian": "Sans" if sans else "Serif",
            "fo:font-weight": "bold" if bold else "normal",
            "style:font-weight-asian": "bold" if bold else "normal",
        })

    paragraph_style("Body", indent=3)
    paragraph_style("TitleKO", 14.2, "center", 16, 8, master="Cover", extra={"fo:line-height": "20pt"})
    paragraph_style("TitleEN", 14, "center", 4, 10, extra={"fo:line-height": "20pt"})
    paragraph_style("AbstractHead", 10.5, "center", 7, 5, sans=True, keep=True)
    paragraph_style("Abstract", 8.8, "justify", 0, 5, indent=3, extra={"fo:line-height": "13.2pt"})
    paragraph_style("Keywords", 8.8, "center", 7, 0)
    paragraph_style("BodyStart", 1, after=0, master="BodyPage",
                    extra={"fo:break-before": "page", "fo:line-height": "1pt"})
    paragraph_style("Chapter", 10.5, "center", 3, 4, sans=True, keep=True)
    paragraph_style("Section", 10, "left", 3, 3, sans=True, keep=True)
    paragraph_style("Caption", 8.5, "left", 2, 1, sans=True, keep=True)
    paragraph_style("FigureCaption", 8.5, "center", 1, 2, sans=True)
    paragraph_style("Figure", 1, "center", 2, 1, keep=True, extra={"fo:line-height": "100%"})
    paragraph_style("Equation", 9.5, "center", 1, 2, extra={"fo:line-height": "100%"})
    paragraph_style("Cell", 8.1, "left", 0, 0, extra={"fo:line-height": "10.5pt"})
    paragraph_style("CellNum", 8.1, "center", 0, 0, extra={"fo:line-height": "10.5pt"})
    paragraph_style("CellHead", 8.1, "center", 0, 0, bold=True, extra={"fo:line-height": "10.5pt"})
    paragraph_style("Note", 8, "left", 1, 2, extra={"fo:line-height": "11pt"})
    paragraph_style("Reference", 8.6, "left", 0, 2,
                    extra={"fo:margin-left": "5mm", "fo:text-indent": "-5mm", "fo:line-height": "11.6pt"})
    paragraph_style("Footer", 8, "center", 0, 0)
    bold_style = node(common, "style:style", {"style:name": "Bold", "style:family": "text"})
    node(bold_style, "style:text-properties", {"fo:font-weight": "bold", "style:font-weight-asian": "bold"})
    auto_styles = node(styles, "office:automatic-styles")
    for name in ["CoverLayout", "BodyLayout"]:
        layout = node(auto_styles, "style:page-layout", {"style:name": name})
        node(layout, "style:page-layout-properties", {
            "fo:page-width": "210mm", "fo:page-height": "297mm",
            "fo:margin-top": "18mm", "fo:margin-bottom": "17mm",
            "fo:margin-left": "20mm", "fo:margin-right": "20mm",
            "style:print-orientation": "portrait",
        })
        if name == "BodyLayout":
            footer_style = node(layout, "style:footer-style")
            node(footer_style, "style:header-footer-properties", {"fo:min-height": "5mm", "fo:margin-top": "5mm"})
    masters = node(styles, "office:master-styles")
    node(masters, "style:master-page", {"style:name": "Cover", "style:page-layout-name": "CoverLayout"})
    master = node(masters, "style:master-page", {"style:name": "BodyPage", "style:page-layout-name": "BodyLayout"})
    footer = node(master, "style:footer")
    fp = node(footer, "text:p", {"text:style-name": "Footer"}, "– ")
    node(fp, "text:page-number", {"text:select-page": "current"}).tail = " –"

    content = ET.Element(q("office:document-content"), {q("office:version"): "1.3"})
    automatic = node(content, "office:automatic-styles")
    section = node(automatic, "style:style", {"style:name": "TwoColumns", "style:family": "section"})
    sp = node(section, "style:section-properties", {"text:dont-balance-text-columns": "false"})
    columns = node(sp, "style:columns", {"fo:column-count": "2", "fo:column-gap": "5mm"})
    node(columns, "style:column", {"style:rel-width": "1*", "fo:start-indent": "0mm", "fo:end-indent": "2.5mm"})
    node(columns, "style:column", {"style:rel-width": "1*", "fo:start-indent": "2.5mm", "fo:end-indent": "0mm"})
    document = node(node(content, "office:body"), "office:text")
    assets = {}
    section_node = None
    in_body = False
    references = False
    wide_context = False
    section_count = 0

    def parent(wide=False):
        nonlocal section_node, section_count
        if not in_body or wide:
            section_node = None
            return document
        if section_node is None:
            section_count += 1
            section_node = node(document, "text:section", {
                "text:name": f"BodySection{section_count}", "text:style-name": "TwoColumns"})
        return section_node

    def append_text(element, value):
        if len(element):
            element[-1].tail = (element[-1].tail or "") + value
        else:
            element.text = (element.text or "") + value

    def graphic(element, data, extension, width, height, description=""):
        path = f"Pictures/asset{len(assets) + 1}.{extension}"
        assets[path] = data
        frame = node(element, "draw:frame", {
            "draw:name": f"Figure{len(assets)}", "text:anchor-type": "as-char",
            "svg:width": f"{width:.3f}mm", "svg:height": f"{height:.3f}mm"})
        node(frame, "draw:image", {"xlink:href": path, "xlink:type": "simple",
                                 "xlink:show": "embed", "xlink:actuate": "onLoad"})
        if description:
            node(frame, "svg:desc", text=description)

    def equation(element, latex, max_width, size=9.5):
        buffer = io.BytesIO()
        math_to_image("$" + latex + "$", buffer, format="svg",
                      prop=FontProperties(size=size), dpi=144)
        data = buffer.getvalue()
        root = ET.fromstring(data)
        width_pt = float(re.sub(r"pt$", "", root.attrib["width"]))
        height_pt = float(re.sub(r"pt$", "", root.attrib["height"]))
        scale = min(1, max_width / (width_pt * 25.4 / 72))
        graphic(element, data, "svg", width_pt * 25.4 / 72 * scale,
                height_pt * 25.4 / 72 * scale, latex)

    def inline(element, value, width=82.5):
        pattern = re.compile(r"\\\((.+?)\\\)|\*\*(.+?)\*\*")
        pos = 0
        for match in pattern.finditer(value):
            append_text(element, value[pos:match.start()])
            if match.group(1) is not None:
                equation(element, match.group(1), width)
            else:
                span = node(element, "text:span", {"text:style-name": "Bold"})
                inline(span, match.group(2), width)
            pos = match.end()
        append_text(element, value[pos:])

    def paragraph(value, style, wide=False):
        p = node(parent(wide), "text:p", {"text:style-name": style})
        inline(p, value, 170 if wide else 82.5)
        return p

    def caption(value):
        return bool(re.match(r"^(?:\*\*)?(?:표|그림|Table|Fig\.?|Figure)\s*\d", value))

    def table(rows, wide):
        width = 170 if wide else 82.5
        name = f"Table{len(automatic) + 1}"
        ts = node(automatic, "style:style", {"style:name": name, "style:family": "table"})
        node(ts, "style:table-properties", {"style:width": f"{width}mm",
             "table:align": "center", "fo:keep-together": "always", "fo:margin-bottom": "2mm"})
        weights = ([2.8, 1, 1.5, 1.05, 1.05, 1.05, 1.1, 1.2] if len(rows[0]) == 8
                   else ([1, 2.2] if len(rows[0]) == 2 else [1.7] + [1] * (len(rows[0]) - 1)))
        tbl = node(parent(wide), "table:table", {"table:name": name, "table:style-name": name})
        for ci, weight in enumerate(weights):
            cn = name + f"C{ci}"
            col = node(automatic, "style:style", {"style:name": cn, "style:family": "table-column"})
            node(col, "style:table-column-properties", {"style:column-width": f"{width * weight / sum(weights):.3f}mm"})
            node(tbl, "table:table-column", {"table:style-name": cn})
        cell_name = name + "Cell"
        cell_style = node(automatic, "style:style", {"style:name": cell_name, "style:family": "table-cell"})
        node(cell_style, "style:table-cell-properties", {
            "fo:border": "0.3pt solid #222222", "fo:padding": "0.8mm", "style:vertical-align": "middle"})
        for ri, row in enumerate(rows):
            container = node(tbl, "table:table-header-rows") if ri == 0 else tbl
            tr = node(container, "table:table-row")
            for ci, value in enumerate(row):
                cell = node(tr, "table:table-cell", {"table:style-name": cell_name, "office:value-type": "string"})
                p = node(cell, "text:p", {"text:style-name": "CellHead" if ri == 0 else
                         ("CellNum" if ci and len(row) > 2 else "Cell")})
                inline(p, value, width * weights[ci] / sum(weights) - 1.6)

    for index, (kind, value) in enumerate(tokens):
        if kind == "heading":
            level, title = value
            if re.match(r"[ⅠⅡⅢⅣⅤ]\.", title) and not in_body:
                paragraph("", "BodyStart", wide=True)
                in_body = True
            if not in_body:
                style = "TitleKO" if level == 1 else ("TitleEN" if level == 2 else "AbstractHead")
                paragraph("요 약" if title in ["초록", "요약"] else title, style, wide=True)
            else:
                references = "참고문헌" in title.replace(" ", "")
                paragraph("참 고 문 헌" if references else title, "Chapter" if level == 2 else "Section")
                wide_context = False
        elif kind == "image":
            description, path = value
            data = (ROOT / path).resolve().read_bytes()
            with Image.open(io.BytesIO(data)) as image:
                width_px, height_px = image.size
            p = paragraph("", "Figure", wide=True)
            graphic(p, data, "png", 170, 170 * height_px / width_px, description)
            wide_context = True
        elif kind == "table":
            wide_context = len(value[0]) > 4
            table(value, wide_context)
        elif kind == "math":
            # Split an annotated equation at its clause breaks, not by shrinking text.
            for part in re.split(r"\\qquad|\\quad", value):
                if part.strip():
                    p = paragraph("", "Equation")
                    equation(p, part.strip().strip(","), 82.5)
            wide_context = False
        elif not in_body:
            is_keywords = value.startswith(("**주제어", "**Keywords", "**Key words"))
            paragraph(value.replace("**Keywords:**", "Key words").replace("**주제어:**", "주제어"),
                      "Keywords" if is_keywords else "Abstract", wide=True)
        else:
            if caption(value):
                for look_kind, look_value in tokens[index + 1:]:
                    if look_kind == "paragraph" and caption(look_value):
                        continue
                    if look_kind == "table":
                        wide_context = len(look_value[0]) > 4
                    break
                style = "FigureCaption" if re.match(r"^(?:\*\*)?(?:그림|Fig|Figure)", value) else "Caption"
                paragraph(value, style, wide_context)
            elif value.startswith("**주:"):
                paragraph(value, "Note", wide_context)
            else:
                wide_context = False
                paragraph(value, "Reference" if references else "Body")

    manifest = ET.Element(q("manifest:manifest"), {q("manifest:version"): "1.3"})
    for path, mime in [("/", "application/vnd.oasis.opendocument.text"),
                       ("content.xml", "text/xml"), ("styles.xml", "text/xml"), ("meta.xml", "text/xml")]:
        node(manifest, "manifest:file-entry", {"manifest:full-path": path, "manifest:media-type": mime})
    for path in assets:
        node(manifest, "manifest:file-entry", {"manifest:full-path": path,
             "manifest:media-type": "image/svg+xml" if path.endswith(".svg") else "image/png"})
    meta = ET.Element(q("office:document-meta"), {q("office:version"): "1.3"})
    node(node(meta, "office:meta"), "dc:title", text=tokens[0][1][1])
    with zipfile.ZipFile(OUTPUT, "w") as archive:
        archive.writestr("mimetype", "application/vnd.oasis.opendocument.text", compress_type=zipfile.ZIP_STORED)
        for path, data in {"content.xml": xml(content), "styles.xml": xml(styles),
                           "meta.xml": xml(meta), "META-INF/manifest.xml": xml(manifest), **assets}.items():
            archive.writestr(path, data, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(OUTPUT) as archive:
        assert archive.testzip() is None
        assert archive.namelist()[0] == "mimetype"
        for name in ["content.xml", "styles.xml", "META-INF/manifest.xml"]:
            ET.fromstring(archive.read(name))
    print(f"ODT_OK {OUTPUT} ({len(tokens)} blocks, {len(assets)} image/equation assets)")


if __name__ == "__main__":
    assert blocks("| A | B |\n|---|---|\n| 1 | 2 |")[0][1] == [["A", "B"], ["1", "2"]]
    assert blocks("\\[\ny=Wh+b\n\\]") == [("math", "y=Wh+b")]
    make_document(SOURCE.read_text(encoding="utf-8"))
