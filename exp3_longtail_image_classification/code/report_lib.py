"""Build the experiment report as a .docx (converted to PDF afterwards)."""
import json
import os

import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = r"D:\deepseek harness_workplace\cifar_longtail"
FIG = os.path.join(ROOT, "figs")
OUTDIR = r"D:\deepseek harness_workplace\cifar_longtail\deliverables"
os.makedirs(OUTDIR, exist_ok=True)

CN = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
EN = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


# ------------------------------------------------------------------ loaders
def jload(name, default=None):
    p = os.path.join(ROOT, "out", name)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return default if default is not None else {}


EDA = jload("eda_summary.json")
BASE = jload("baseline_classic.json", [])
LADDER = jload("exp2_ladder.json", {})
FINAL = jload("results_final.json", {})
OOFREP = jload("oof_report.json", {})
SELF = jload("exp3_selftrain.json", [])


def f4(x):
    return f"{x:.4f}" if isinstance(x, (int, float)) else "—"


def pct(x):
    return f"{100 * x:.1f}%" if isinstance(x, (int, float)) else "—"


# ------------------------------------------------------------------ docx utils
def set_cn_font(run, size=None, bold=None, color=None, font="宋体", east="宋体"):
    run.font.name = font
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), font)
    rFonts.set(qn("w:hAnsi"), font)
    rFonts.set(qn("w:eastAsia"), east)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def add_field(paragraph, instr):
    r = paragraph.add_run()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), instr)
    t = OxmlElement("w:t")
    t.text = "1"
    rr = OxmlElement("w:r")
    rr.append(t)
    fld.append(rr)
    r._element.addnext(fld)


class Report:
    def __init__(self):
        self.doc = Document()
        sec = self.doc.sections[0]
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.4)
        sec.bottom_margin = Cm(2.2)
        sec.left_margin = Cm(2.5)
        sec.right_margin = Cm(2.4)
        st = self.doc.styles["Normal"]
        st.font.name = "宋体"
        st.font.size = Pt(10.5)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        st.paragraph_format.line_spacing = 1.42
        st.paragraph_format.space_after = Pt(3)
        self.fig_no = 0
        self.tab_no = 0

    # ---------- text ----------
    def h1(self, text):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(7)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        set_cn_font(r, 15, True, (0x1F, 0x3D, 0x7A), font="黑体", east="黑体")

    def h2(self, text):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(9)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        set_cn_font(r, 11.8, True, (0x2E, 0x54, 0x8C), font="黑体", east="黑体")

    def h3(self, text):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        set_cn_font(r, 10.8, True, (0x33, 0x33, 0x33), font="黑体", east="黑体")

    def p(self, text, indent=True, size=10.5, align=None, space_after=3, bold=False,
          color=None):
        par = self.doc.add_paragraph()
        pf = par.paragraph_format
        if indent:
            pf.first_line_indent = Pt(size * 2)
        pf.space_after = Pt(space_after)
        pf.line_spacing = 1.42
        if align == "center":
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif align == "justify":
            par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        # allow **bold** segments
        parts = text.split("**")
        for i, seg in enumerate(parts):
            if not seg:
                continue
            r = par.add_run(seg)
            set_cn_font(r, size, bold or (i % 2 == 1), color)
        return par

    def bullet(self, text, size=10.5):
        par = self.doc.add_paragraph()
        pf = par.paragraph_format
        pf.left_indent = Pt(21)
        pf.first_line_indent = Pt(-10.5)
        pf.space_after = Pt(2)
        pf.line_spacing = 1.4
        parts = text.split("**")
        r0 = par.add_run("· ")
        set_cn_font(r0, size)
        for i, seg in enumerate(parts):
            if not seg:
                continue
            r = par.add_run(seg)
            set_cn_font(r, size, i % 2 == 1)
        return par

    def formula(self, name, width_cm=12.5, caption=None):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run()
        r.add_picture(os.path.join(FIG, "formulas", f"{name}.png"), width=Cm(width_cm))

    def figure(self, fname, caption, width_cm=15.0, space_before=6):
        path = os.path.join(FIG, fname)
        if not os.path.exists(path):
            print(f"[warn] missing figure {fname}, skipped")
            return None
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(path, width=Cm(width_cm))
        self.fig_no += 1
        c = self.doc.add_paragraph()
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.space_after = Pt(9)
        r = c.add_run(f"图 {self.fig_no}  {caption}")
        set_cn_font(r, 9, False, (0x44, 0x44, 0x44))
        return self.fig_no

    def table(self, header, rows, caption, widths=None, font_size=9,
              align_center_cols=None, highlight_row=None):
        self.tab_no += 1
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_before = Pt(8)
        cap.paragraph_format.space_after = Pt(3)
        cap.paragraph_format.keep_with_next = True
        r = cap.add_run(f"表 {self.tab_no}  {caption}")
        set_cn_font(r, 9, True, (0x22, 0x22, 0x22))

        t = self.doc.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        hdr = t.rows[0].cells
        for i, h in enumerate(header):
            hdr[i].text = ""
            par = hdr[i].paragraphs[0]
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.space_after = Pt(1)
            par.paragraph_format.line_spacing = 1.0
            rr = par.add_run(str(h))
            set_cn_font(rr, font_size, True)
            shd = OxmlElement("w:shd")
            shd.set(qn("w:fill"), "DCE6F1")
            hdr[i]._tc.get_or_add_tcPr().append(shd)
        # repeat the header row when the table spans pages
        trPr = t.rows[0]._tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader")
        th.set(qn("w:val"), "true")
        trPr.append(th)
        for ri, row in enumerate(rows):
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                par = cells[i].paragraphs[0]
                par.paragraph_format.space_after = Pt(1)
                par.paragraph_format.line_spacing = 1.0
                if align_center_cols is None or i in align_center_cols or i == 0:
                    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                rr = par.add_run(str(v))
                bold = highlight_row is not None and ri == highlight_row
                set_cn_font(rr, font_size, bold)
        if widths:
            for i, w in enumerate(widths):
                for row in t.rows:
                    row.cells[i].width = Cm(w)
        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(2)
        sp.paragraph_format.line_spacing = 1.0
        return self.tab_no

    def save(self, path):
        self.doc.save(path)
