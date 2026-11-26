"""Build the CS877 Project Deliverable 1 Word document."""
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

PAPER = ("Generative AI-based approach for player behavior analysis and gray area identification "
         "(K & Sankaran, Frontiers in Artificial Intelligence, 2026, doi:10.3389/frai.2026.1730018)")

STATUS = (
    "Finished: obtained the Aion Game Bot Detection dataset (OCS Lab, HKSecurity) and verified it "
    "(49,739 characters, 115 features, 6,250 bots / 43,489 humans); set up a Python 3.12 environment; "
    "reproduced the paper's Random Forest baseline with 10-fold stratified CV (95.69% accuracy). "
    "Also benchmarked 13 classifiers: LightGBM reached 95.80%, while the paper's stacked ensemble gave "
    "no gain at 20x the training time. Found that the paper's three-class label counts do not match the "
    "public data. In progress: analysing the ~25% of bots every model misses. Next: timing features from "
    "raw login logs, then CTGAN and anomaly-score features."
)

GREY = RGBColor(0x80, 0x80, 0x80)


def shade(cell, hex_fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def set_row_height(row, cm):
    tr_pr = row._tr.get_or_add_trPr()
    h = OxmlElement("w:trHeight")
    h.set(qn("w:val"), str(int(cm * 567)))
    h.set(qn("w:hRule"), "atLeast")
    tr_pr.append(h)


def heading(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(12)
    return p


def para(doc, text, size=10.5, after=3, italic=False, color=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(after)
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.italic = italic
    if color:
        r.font.color.rgb = color
    return p


def label_value(doc, label, value):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(1)
    p.add_run(f"{label}: ").bold = True
    p.add_run(value)


def screenshot_box(doc, caption, height_cm):
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = t.rows[0].cells[0]
    set_row_height(t.rows[0], height_cm)
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"[ Paste {caption} here ]")
    r.font.color.rgb = GREY
    r.italic = True


def main():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(2))
    sec.top_margin = sec.bottom_margin = Cm(1.6)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)

    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("CS877 Artificial Intelligence & Machine Learning: Project Deliverable 1")
    r.bold = True
    r.font.size = Pt(14)
    label_value(doc, "Name", "____________________________")
    label_value(doc, "Registration No.", "____________________________")
    label_value(doc, "Selected paper", PAPER)

    heading(doc, "1. Status")
    para(doc, STATUS)

    heading(doc, "2. Evidence that the data exists")
    para(doc, "Source: OCS Lab, HKSecurity Game Bot Detection dataset "
              "(https://ocslab.hksecurity.net/Datasets/game-bot-detection), downloaded via the public Dropbox "
              "link on that page (540 MB of CSV). The five per-character feature tables are merged on Actor. "
              "Loaded: 49,739 rows x 118 columns (115 features + Actor, A_Acc, Type). "
              "Class balance: Human 43,489 (87.4%), Bot 6,250 (12.6%).")
    screenshot_box(doc, "Screenshot 1: output of deliverable1.py, sections header to 3 "
                        "(source, rows/columns, class balance, first five rows)", 8.5)

    heading(doc, "3. Evidence that the code runs")
    para(doc, "Command: .venv\\Scripts\\python.exe deliverable1.py. The script prints its start and finish "
              "time, loads and merges the data, prints summary statistics and runs a 10-fold Random Forest "
              "baseline in about 30 seconds without errors.")
    screenshot_box(doc, "Screenshot 2: end of the same run, showing sections 4-5 and the "
                        "'Run finished' timestamp, with the system clock visible", 8.5)

    heading(doc, "4. Baseline result: paper vs. our run")
    para(doc, "Metric: classification accuracy of the Random Forest baseline. Reported in the paper as 95.9% "
              "(Section 4.3.1 and Table 11).")
    rows = [("Metric", "Paper (Table 11)", "Our run (10-fold CV)"),
            ("Accuracy", "95.9%", "95.69%"),
            ("ROC-AUC", "0.916", "0.910"),
            ("Bot recall", "not reported", "0.728")]
    tbl = doc.add_table(rows=len(rows), cols=3)
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            cell = tbl.rows[i].cells[j]
            cell.width = Cm(5.6)
            cell.text = text
            cell.paragraphs[0].runs[0].font.size = Pt(10)
            if i == 0:
                cell.paragraphs[0].runs[0].bold = True
                shade(cell, "D9E2F3")
    para(doc, "", after=2)
    para(doc, "Reason for the difference: the paper reports three classes (legitimate, bot, gray-area) with "
              "re-labelled counts (4,570 bots + 1,969 gray-area) and does not state its split protocol, whereas "
              "the public data is binary (6,250 bots). We use all 49,739 characters with 10-fold stratified CV; "
              "a 0.2-point gap is within what these setup differences explain.")

    doc.save("CS877_Deliverable1.docx")
    print("Saved CS877_Deliverable1.docx")


if __name__ == "__main__":
    main()
