"""render/pptx/layout.json (from tools/extract.mjs) + render/notes.json -> render/habs_team12_final.pptx.
Editable deck: every text is a text box, swatches and dots are shapes, charts are SVG pictures
(PNG fallback; right-click > Convert to Shape in PowerPoint to edit them). Needs Inter installed (render/fonts)."""
import json
import re
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.opc.package import Part
from pptx.opc.packuri import PackURI
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

R = Path(__file__).resolve().parents[1] / "render"
L = json.loads((R / "pptx/layout.json").read_text())
NOTES = json.loads((R / "notes.json").read_text())
assert len(L) == len(NOTES), (len(L), len(NOTES))
PX = 6350  # EMU per CSS px: 1920 px = 13.333 in
FAM = {300: "Inter Light", 400: "Inter", 500: "Inter Medium", 600: "Inter SemiBold", 700: "Inter Bold"}
SVG_NS = "http://schemas.microsoft.com/office/drawing/2016/SVG/main"


def E(v):
    return Emu(round(v * PX))


def rgba(css):
    v = [float(x) for x in re.findall(r"[\d.]+", css)]
    return RGBColor(*(round(c) for c in v[:3])), (v[3] if len(v) > 3 else 1.0)


def no_style(shape):
    st = shape._element.find(qn("p:style"))
    if st is not None:
        shape._element.remove(st)


def add_text(slide, it):
    b, one = it["box"], it["lines"] <= 1
    align = {"center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT, "end": PP_ALIGN.RIGHT}.get(it["align"], PP_ALIGN.LEFT)
    x, w = b["x"], b["w"]
    if align == PP_ALIGN.LEFT:  # start where the glyphs start (after a legend swatch, for instance)
        x, w = it["tx"], (it["tw"] * 1.06 + 8 if one else (b["x"] + w - it["tx"]) * 1.02 + 4)  # slack keeps the line count
    else:
        pad = w * .04 + 8
        x, w = x - (pad if align == PP_ALIGN.CENTER else 2 * pad), w + 2 * pad
    tb = slide.shapes.add_textbox(E(x), E(b["y"]), E(w), E(b["h"]))
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = not (one and align == PP_ALIGN.LEFT)
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = Pt(it["lh"] / 2)
    p.space_before = p.space_after = Pt(0)
    for r in it["runs"]:
        if r.get("br"):
            p.add_line_break()
            continue
        run = p.add_run()
        run.text = r["text"]
        f = run.font
        f.name = FAM[min(FAM, key=lambda k: abs(k - r["weight"]))]
        f.size = Pt(r["size"] / 2)
        f.bold = False
        f.italic = r["italic"] or None
        col, a = rgba(r["color"])
        f.color.rgb = col
        if a < 0.999:
            etree.SubElement(f.color._color._xClr, qn("a:alpha"), val=str(round(a * 100000)))
        if r["spacing"]:
            run._r.get_or_add_rPr().set("spc", str(round(r["spacing"] / 2 * 100)))
    tb.name = "Text"


def add_shape(slide, it):
    b = dict(it["box"])
    if "line" in it:  # inset ring: PowerPoint centers the stroke on the edge, so move it in by half a stroke
        h = it["lw"] / 2
        b = dict(x=b["x"] + h, y=b["y"] + h, w=b["w"] - 2 * h, h=b["h"] - 2 * h)
    m = min(b["w"], b["h"])
    kind = MSO_SHAPE.OVAL if it["radius"] >= m / 2 - .5 else MSO_SHAPE.ROUNDED_RECTANGLE if it["radius"] else MSO_SHAPE.RECTANGLE
    s = slide.shapes.add_shape(kind, E(b["x"]), E(b["y"]), E(b["w"]), E(b["h"]))
    no_style(s)
    if kind == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = min(it["radius"] / m, .5)
    if "fill" in it:
        col, a = rgba(it["fill"])
        s.fill.solid()
        s.fill.fore_color.rgb = col
        if a * it.get("opacity", 1) < 0.999:
            etree.SubElement(s.fill.fore_color._color._xClr, qn("a:alpha"), val=str(round(a * it.get("opacity", 1) * 100000)))
        s.line.fill.background()
    else:
        s.fill.background()
        col, _ = rgba(it["line"])
        s.line.color.rgb = col
        s.line.width = Pt(it["lw"] / 2)
    s.name = "Marker"


def add_svg(slide, it, n):
    b = it["box"]
    pic = slide.shapes.add_picture(str(R / "pptx" / it["png"]), E(b["x"]), E(b["y"]), E(b["w"]), E(b["h"]))
    svg = (R / "pptx" / it["svgfile"]).read_bytes()
    part = Part(PackURI(f"/ppt/media/chart_{n}.svg"), "image/svg+xml", slide.part.package, svg)
    rid = slide.part.relate_to(part, RT.IMAGE)
    blip = pic._element.find(".//" + qn("a:blip"))
    ext = etree.SubElement(etree.SubElement(blip, qn("a:extLst")), qn("a:ext"), uri="{96DAC541-7B7A-43D3-8B79-37D633B846F1}")
    etree.SubElement(ext, f"{{{SVG_NS}}}svgBlip", nsmap={"asvg": SVG_NS}).set(qn("r:embed"), rid)
    label = re.search(r'aria-label="([^"]*)"', svg.decode())
    pic._element.nvPicPr.cNvPr.set("descr", label.group(1) if label else "Chart")
    pic.name = "Chart"


prs = Presentation()
prs.slide_width, prs.slide_height = Emu(1920 * PX), Emu(1080 * PX)
n_svg = 0
for data, note in zip(L, NOTES):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    col, _ = rgba(data["bg"])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = col
    for it in data["items"]:
        if it["type"] == "text":
            add_text(s, it)
        elif it["type"] == "shape":
            add_shape(s, it)
        elif it["type"] == "img":
            b = it["box"]
            pic = s.shapes.add_picture(it["src"], E(b["x"]), E(b["y"]), E(b["w"]), E(b["h"]))
            pic._element.nvPicPr.cNvPr.set("descr", it["alt"])
        else:
            n_svg += 1
            add_svg(s, it, n_svg)
    head = f"{note['speaker']}, {note['secs']} s, {note['title']}" if note["secs"] else f"Backup, {note['title']}"
    s.notes_slide.notes_text_frame.text = f"{head}\n\n{note['notes']}"
out = R / "habs_team12_final.pptx"
prs.save(out)
print(f"{out.name}: {len(L)} slides, {n_svg} SVG charts")
