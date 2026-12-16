"""Post-process the pandoc-generated DOCX: tighter margins and smaller table fonts (preserves OMML math)."""
import sys
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_LINE_SPACING


def polish(src, dst):
    doc = Document(src)
    for sec in doc.sections:
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.7)
        sec.right_margin = Inches(0.7)
    # Body style a little tighter; keep headings.
    for name in ["Normal", "Body Text"]:
        if name in doc.styles:
            st = doc.styles[name]
            st.font.size = Pt(10.5)
    for table in doc.tables:
        table.autofit = True
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = Pt(0)
                    p.paragraph_format.space_after = Pt(0)
                    p.paragraph_format.line_spacing = 1.0
                    for run in p.runs:
                        run.font.size = Pt(7.5)
    doc.save(dst)


if __name__ == "__main__":
    polish(sys.argv[1], sys.argv[2])
