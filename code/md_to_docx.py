"""Convert the project's Markdown paper into a formatted Word document.

Only numpy/Pillow and python-docx are used.  LaTeX is converted to readable
Unicode formulas with super/subscripts; this is a convenience preview, while
the Markdown file remains the authoritative version for LaTeX formulas.
"""
import os
import re
import sys
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = os.path.join(os.path.dirname(__file__), "..")
PAPER = os.path.join(ROOT, "paper", "time-varying-seasonality-paper.md")
OUT = os.path.join(ROOT, "paper", "time-varying-seasonality-paper.docx")

SYMBOL_MAP = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "Delta": "Δ",
    "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ",
    "iota": "ι", "kappa": "κ", "lambda": "λ", "Lambda": "Λ", "mu": "μ",
    "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ",
    "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Omega": "Ω", "Gamma": "Γ", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ",
    "le": "≤", "ge": "≥", "to": "→", "rightarrow": "→", "Rightarrow": "⇒",
    "times": "×", "cdot": "·", "pm": "±", "approx": "≈", "infty": "∞",
    "in": "∈", "notin": "∉", "sim": "∼", "gg": "≫", "ll": "≪", "ne": "≠",
    "neq": "≠", "equiv": "≡", "mid": "|", "cup": "∪", "bigcup": "⋃",
    "cap": "∩", "sum": "Σ", "prod": "∏", "int": "∫", "partial": "∂",
    "nabla": "∇", "oplus": "⊕", "top": "T", "square": "∎", "dots": "…",
    "cdots": "…", "vdots": "⋮", "quad": " ", "qquad": "  ",
    "left": "", "right": "", "big": "", "Big": "", "bigg": "", "Bigg": "",
}
FUNC_NAMES = {"sin", "cos", "log", "exp", "min", "max", "arg", "lim", "det", "Var"}


def find_matching(s, i):
    """Find matching closing brace for s[i] == '{'."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return j
    return -1


def hat(s):
    if not s:
        return s
    if len(s) == 1:
        return s + "\u0302"
    # put a combining hat over the last character for simple identifiers
    return s[:-1] + s[-1] + "\u0302"


def parse_arg_raw(x, k):
    """Read one TeX argument (brace group, command or single character)."""
    n = len(x)
    while k < n and x[k] == " ":
        k += 1
    if k >= n:
        return "", k
    if x[k] == "{":
        e = find_matching(x, k)
        if e == -1:
            return x[k + 1:], n
        return x[k + 1:e], e + 1
    if x[k] == "\\":
        m = re.match(r"\\([A-Za-z]+)", x[k:])
        if m:
            return m.group(0), k + len(m.group(0))
    return x[k], k + 1


def convert_latex(x):
    x = x.replace(r"\begin{pmatrix}1&1\\0&1\end{pmatrix}", "[[1, 1], [0, 1]]")
    x = x.replace(r"\(", "(").replace(r"\)", ")")
    out = []
    i = 0
    n = len(x)
    while i < n:
        ch = x[i]
        if ch == "\\":
            m = re.match(r"\\([A-Za-z]+)", x[i:])
            if m:
                cmd = m.group(1)
                j = i + len(m.group(0))
                if cmd in ("frac", "sqrt", "text", "textrm", "mathrm", "operatorname",
                           "mathcal", "mathbb", "hat", "tilde", "bar", "mathbf", "boldsymbol"):
                    if cmd == "frac":
                        a_raw, k2 = parse_arg_raw(x, j)
                        b_raw, k2 = parse_arg_raw(x, k2)
                        aa, bb = convert_latex(a_raw), convert_latex(b_raw)
                        out.append(f"{aa}/{bb}" if len(aa) <= 2 and len(bb) <= 2 else f"({aa})/({bb})")
                        i = k2
                        continue
                    a_raw, k2 = parse_arg_raw(x, j)
                    if cmd == "sqrt":
                        out.append("√(" + convert_latex(a_raw) + ")")
                    elif cmd in ("text", "textrm", "operatorname"):
                        out.append(a_raw)
                    elif cmd == "mathrm":
                        out.append(convert_latex(a_raw))
                    elif cmd == "mathcal":
                        out.append(convert_latex(a_raw))
                    elif cmd == "mathbb":
                        mp = {"R": "ℝ", "N": "ℕ", "Z": "ℤ", "E": "𝔼", "F": "𝔽"}
                        out.append("".join(mp.get(c, c) for c in convert_latex(a_raw)))
                    elif cmd == "hat":
                        out.append(hat(convert_latex(a_raw)))
                    else:  # tilde, bar, mathbf, boldsymbol
                        out.append(convert_latex(a_raw))
                    i = k2
                    continue
                if cmd in SYMBOL_MAP:
                    out.append(SYMBOL_MAP[cmd])
                    i = j
                    continue
                if cmd in FUNC_NAMES:
                    out.append(cmd + " ")
                    i = j
                    continue
                # unknown command -> keep letters
                out.append(cmd)
                i = j
                continue
            else:
                nxt = x[i + 1] if i + 1 < n else ""
                if nxt == "|":
                    out.append("‖")
                    i += 2
                    continue
                if nxt in ",;:! ":
                    out.append(" ")
                    i += 2
                    continue
                if nxt == "{":
                    out.append("{")
                    i += 2
                    continue
                if nxt == "}":
                    out.append("}")
                    i += 2
                    continue
                if nxt == "\\":
                    out.append("\n")
                    i += 2
                    continue
                out.append(nxt)
                i += 2
                continue
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def set_run_font(run, name="Times New Roman", east="宋体", size=None, bold=None, italic=None):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:eastAsia"), east)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic


def add_math_runs(paragraph, s, size=11):
    """Add converted LaTeX string with super/subscripts."""
    buf = []

    def flush():
        if buf:
            run = paragraph.add_run("".join(buf))
            set_run_font(run, name="Cambria Math", east="宋体", size=size)
            buf.clear()

    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in "^_" and i + 1 < n:
            flush()
            i += 1
            if s[i] == "{":
                e = find_matching(s, i)
                if e == -1:
                    content = s[i + 1:]
                    i = n
                else:
                    content = s[i + 1:e]
                    i = e + 1
            else:
                content = s[i]
                i += 1
            content = content.replace("{", "").replace("}", "")
            run = paragraph.add_run(content)
            set_run_font(run, name="Cambria Math", east="宋体", size=size)
            if ch == "^":
                run.font.superscript = True
            else:
                run.font.subscript = True
        elif ch in "{}":
            i += 1
        else:
            buf.append(ch)
            i += 1
    flush()


def add_inline(paragraph, text, size=11, base_bold=False, base_italic=False):
    """Parse markdown + $math$ inline into runs."""
    i = 0
    n = len(text)
    buf = []
    bold = base_bold
    italic = base_italic
    math = False

    def flush():
        if not buf:
            return
        s = "".join(buf)
        buf.clear()
        if math:
            add_math_runs(paragraph, convert_latex(s), size=size)
        else:
            # strip stray markdown code backticks
            s = s.replace("`", "")
            run = paragraph.add_run(s)
            set_run_font(run, name="Times New Roman", east="宋体", size=size,
                         bold=bold, italic=italic)

    while i < n:
        if text.startswith("**", i) and not math:
            flush()
            bold = not bold
            i += 2
        elif text[i] == "*" and not math:
            flush()
            italic = not italic
            i += 1
        elif text[i] == "$" and not (i + 1 < n and text[i + 1] == "$"):
            flush()
            math = not math
            i += 1
        else:
            buf.append(text[i])
            i += 1
    flush()


def set_cell_text(cell, text, size=8.5, bold=False):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.space_before = Pt(1)
    add_inline(p, text, size=size, base_bold=bold)


def add_heading(doc, text, level):
    sizes = {0: 20, 1: 15, 2: 12.5}
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10 if level > 0 else 0)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    if level == 0:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    set_run_font(run, name="Times New Roman", east="黑体", size=sizes.get(level, 12), bold=True)
    return p


def add_paragraph(doc, text, size=10.5, align=None, bold=False, italic=False,
                  space_before=0, space_after=4, indent=None, hanging=None, first_line=None):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.25
    if align is not None:
        p.alignment = align
    if indent is not None:
        pf.left_indent = Inches(indent)
    if hanging is not None:
        pf.first_line_indent = Inches(-hanging)
    if first_line is not None:
        pf.first_line_indent = Inches(first_line)
    add_inline(p, text, size=size, base_bold=bold, base_italic=italic)
    return p


def add_equation(doc, text, size=10.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(5)
    add_math_runs(p, convert_latex(text.strip("$").strip()), size=size)
    return p


def add_table(doc, rows):
    n_cols = len(rows[0])
    table = doc.add_table(rows=len(rows), cols=n_cols)
    table.style = "Table Grid"
    table.autofit = True
    for ri, row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        tr_pr.append(cant)
        if ri == 0:
            header = OxmlElement("w:tblHeader")
            header.set(qn("w:val"), "true")
            tr_pr.append(header)
    for ri, row in enumerate(rows):
        for ci in range(n_cols):
            txt = row[ci] if ci < len(row) else ""
            cell = table.cell(ri, ci)
            set_cell_text(cell, txt, size=8.5, bold=(ri == 0))
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    return table


def add_image(doc, path, alt):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run()
    run.add_picture(path, width=Inches(6.2))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    add_inline(cap, alt, size=9)


def is_image(line):
    return re.match(r"^!\[(.*)\]\((.*)\)\s*$", line)


def parse_table_row(line):
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def build_docx():
    lines = open(PAPER, encoding="utf-8").read().splitlines()
    doc = Document()
    # page margins
    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)
    # default styles
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    i = 0
    n = len(lines)
    paragraph_buf = []

    def flush_paragraph():
        if paragraph_buf:
            text = " ".join(x.strip() for x in paragraph_buf)
            add_paragraph(doc, text)
            paragraph_buf.clear()

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if stripped == "":
            flush_paragraph()
            i += 1
            continue
        if stripped == "---":
            flush_paragraph()
            i += 1
            continue
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            flush_paragraph()
            add_equation(doc, stripped)
            i += 1
            continue
        m_img = is_image(stripped)
        if m_img:
            flush_paragraph()
            alt, rel = m_img.group(1), m_img.group(2)
            path = os.path.normpath(os.path.join(os.path.dirname(PAPER), rel))
            if os.path.exists(path):
                add_image(doc, path, alt)
            else:
                add_paragraph(doc, "[Missing image: " + rel + "]")
            i += 1
            continue
        if stripped.startswith("|"):
            flush_paragraph()
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                row = parse_table_row(lines[i].strip())
                if not all(re.match(r"^:?-+:?$", c) for c in row if c):
                    rows.append(row)
                i += 1
            if rows:
                add_table(doc, rows)
            continue
        if stripped.startswith("# "):
            flush_paragraph()
            add_heading(doc, stripped[2:].strip(), 0)
            i += 1
            continue
        if stripped.startswith("## "):
            flush_paragraph()
            add_heading(doc, stripped[3:].strip(), 1)
            i += 1
            continue
        if stripped.startswith("### "):
            flush_paragraph()
            add_heading(doc, stripped[4:].strip(), 2)
            i += 1
            continue
        if stripped.startswith("**表 "):
            flush_paragraph()
            add_paragraph(doc, stripped, size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER,
                          space_before=6, space_after=3)
            i += 1
            continue
        if re.match(r"^-\s+", stripped):
            flush_paragraph()
            add_paragraph(doc, "• " + re.sub(r"^-\s+", "", stripped), size=10.5,
                          indent=0.3, hanging=0.2, space_after=2)
            i += 1
            continue
        if re.match(r"^\d+\.\s+", stripped) and i > 0:
            # numbered list / reference list: keep literal number, hanging indent
            flush_paragraph()
            add_paragraph(doc, stripped, size=10.5, indent=0.3, hanging=0.25, space_after=2)
            i += 1
            continue
        if stripped.startswith("**Trustworthy Time-Varying Seasonal Decomposition"):
            flush_paragraph()
            add_paragraph(doc, stripped, size=12, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)
            i += 1
            continue
        paragraph_buf.append(line)
        i += 1
    flush_paragraph()
    doc.core_properties.title = "时变季节分解的可信度：一个无泄漏评测框架与可解释参照系"
    doc.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    build_docx()
