"""Build the Deliverable 2 deck as .pptx (python-pptx), numbers read from results/.

    .venv\\Scripts\\python.exe make_slides.py

Every text box is also measured against the real font files (C:\\Windows\\Fonts) and the script
prints any box whose text would not fit, since no renderer is installed on this machine.
"""
import copy
from pathlib import Path

import pandas as pd
from lxml import etree
from PIL import ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
NAME, REGNO = "Syed Muhammad Usama Bin Aqil", "00000582485"
OUT = ROOT / f"{REGNO}_Syed_Muhammad_Usama_Bin_Aqil.pptx"
REPO = "github.com/Usama-1097/cs877-gamebot-reproduction"
N_SLIDES = 6

# ---------------------------------------------------------------- palette and type
NAVY, NAVY2 = "14213D", "1F2E4F"
BODY, MUTED = "3E4A5E", "6B7384"
TINT, LINE = "EEF2F7", "D5DBE5"
ORANGE, ORANGE_TXT, ORANGE_ON_DARK = "E07A2E", "B4501C", "F0A060"
BLUE, GRAYBAR, ON_DARK, WHITE = "2F6FBF", "AEB6C4", "C9D3E3", "FFFFFF"
HEAD, TEXT = "Cambria", "Calibri"
THEME = {"dk1": NAVY, "lt1": WHITE, "dk2": NAVY2, "lt2": TINT, "accent1": ORANGE, "accent2": BLUE,
         "accent3": GRAYBAR, "accent4": "2E9E8F", "accent5": MUTED, "accent6": "F2B134",
         "hlink": BLUE, "folHlink": MUTED}

SW, SH, ML = 13.333, 7.5, 0.6
CW = SW - 2 * ML


def rgb(h):
    return RGBColor.from_string(h)


# ---------------------------------------------------------------- text-fit check (no renderer here)
FONT_DIR = Path("C:/Windows/Fonts")
FONT_FILES = {("Calibri", 0, 0): "calibri.ttf", ("Calibri", 1, 0): "calibrib.ttf", ("Calibri", 0, 1): "calibrii.ttf",
              ("Calibri", 1, 1): "calibriz.ttf", ("Cambria", 0, 0): "cambria.ttc", ("Cambria", 1, 0): "cambriab.ttf",
              ("Cambria", 0, 1): "cambriai.ttf", ("Cambria", 1, 1): "cambriaz.ttf"}
_fonts, CHECKS = {}, []


def _font(fam, bold, ital, size):
    key = (fam, int(bold), int(ital), size)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(str(FONT_DIR / FONT_FILES[key[:3]]), size=int(round(size * 10)))
    return _fonts[key]


def _width(text, fam, bold, ital, size):
    return _font(fam, bold, ital, size).getlength(text) / 10.0   # points


def measure(paras, width_pt):
    """Height in points of paragraphs wrapped to width_pt, plus words that cannot fit a line."""
    total, too_long = 0.0, []
    for p in paras:
        avail = width_pt - p["indent"] * 72
        lines, cur, cur_max = [], 0.0, 0
        for text, fam, size, bold, ital in p["runs"]:
            for i, word in enumerate(text.split(" ")):
                sep = _width(" ", fam, bold, ital, size) if (i > 0 or cur > 0) else 0.0
                w = _width(word, fam, bold, ital, size)
                if w > avail:
                    too_long.append(word)
                if cur > 0 and cur + sep + w > avail:
                    lines.append(cur_max)
                    cur, cur_max = w, size
                else:
                    cur += sep + w
                    cur_max = max(cur_max, size)
        lines.append(cur_max or p["runs"][0][2])
        # 1.22 em per line (Calibri's own line height) plus a 3% margin for renderer differences
        total += sum(s * 1.22 * 1.03 * p["ls"] for s in lines) + p["after"] + p["before"]
        p["n_lines"] = len(lines)
    return total, too_long


def check_all():
    problems = 0
    for c in CHECKS:
        h_need, too_long = measure(c["paras"], (c["w"] - c["ml"] - c["mr"]) * 72)
        h_have = (c["h"] - c["mt"] - c["mb"]) * 72
        if h_need > h_have + 0.5 or too_long:
            problems += 1
            print(f"  ! slide {c['slide']} '{c['name']}': needs {h_need:.0f} pt, has {h_have:.0f} pt"
                  + (f"; word too wide: {too_long}" if too_long else ""))
    print(f"text-fit check: {len(CHECKS)} boxes, {problems} problem(s)")
    return problems


# ---------------------------------------------------------------- building blocks
def P(*runs, size=14, color=BODY, bold=False, italic=False, font=TEXT, align=None, after=0, before=0,
      ls=1.0, bullet=False, caps=False, spacing=None):
    """A paragraph. Each run is a str or (str, {overrides})."""
    out = []
    for r in runs:
        text, o = (r, {}) if isinstance(r, str) else r
        out.append({"text": text.upper() if caps else text, "size": o.get("size", size), "color": o.get("color", color),
                    "bold": o.get("bold", bold), "italic": o.get("italic", italic), "font": o.get("font", font),
                    "link": o.get("link")})
    return {"runs": out, "align": align, "after": after, "before": before, "ls": ls, "bullet": bullet,
            "spacing": spacing}


def _bullet(p, color):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(0.2)))
    pPr.set("indent", str(-Inches(0.2)))
    clr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(clr, qn("a:srgbClr")).set("val", color)
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", "•")


def fill_text(tf, paras):
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    for i, spec in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if spec["align"]:
            p.alignment = spec["align"]
        p.space_after, p.space_before = Pt(spec["after"]), Pt(spec["before"])
        p.line_spacing = spec["ls"]
        if spec["bullet"]:
            _bullet(p, ORANGE)
        for r in spec["runs"]:
            run = p.add_run()
            run.text = r["text"]
            f = run.font
            f.size, f.bold, f.italic = Pt(r["size"]), r["bold"], r["italic"]
            f.color.rgb = rgb(r["color"])
            if r["font"] != TEXT:
                f.name = r["font"]
            if spec["spacing"]:
                run._r.get_or_add_rPr().set("spc", str(spec["spacing"]))
            if r["link"]:
                run.hyperlink.address = r["link"]


def box(slide, n, name, x, y, w, h, paras, shape=None, fill=None, line=None, radius=0.06,
        margins=(0.0, 0.0, 0.0, 0.0), anchor=MSO_ANCHOR.TOP, check=True):
    """Text box (shape=None) or filled auto-shape with text; registers it for the text-fit check."""
    if shape is None:
        s = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    else:
        s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            s.adjustments[0] = radius
        s.shadow.inherit = False
    s.name = name
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    elif shape is not None:
        s.fill.background()
    if shape is not None:
        if line:
            s.line.color.rgb = rgb(line)
            s.line.width = Pt(1)
        else:
            s.line.fill.background()
    tf = s.text_frame
    tf.margin_left, tf.margin_right, tf.margin_top, tf.margin_bottom = (Inches(m) for m in margins)
    tf.vertical_anchor = anchor
    if paras:
        fill_text(tf, paras)
        if check:
            CHECKS.append({"slide": n, "name": name, "w": w, "h": h, "ml": margins[0], "mr": margins[1],
                           "mt": margins[2], "mb": margins[3],
                           "paras": [{"runs": [(r["text"], r["font"], r["size"], r["bold"], r["italic"]) for r in p["runs"]],
                                      "after": p["after"], "before": p["before"], "ls": p["ls"],
                                      "indent": 0.2 if p["bullet"] else 0.0} for p in paras]})
    return s


def shape(slide, kind, name, x, y, w, h, fill, line=None):
    s = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    s.name = name
    s.shadow.inherit = False
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
    else:
        s.line.fill.background()
    return s


def badge(slide, n, name, x, y, d, label, fill=ORANGE, size=16):
    box(slide, n, name, x, y, d, d, [P(label, size=size, bold=True, color=WHITE, align=PP_ALIGN.CENTER)],
        shape=MSO_SHAPE.OVAL, fill=fill, anchor=MSO_ANCHOR.MIDDLE, check=False)


def content_slide(prs, layout, n, title, kicker):
    s = prs.slides.add_slide(layout)
    s.shapes.title.text = title
    s.shapes.title.name = "Title"
    CHECKS.append({"slide": n, "name": "Title", "w": 11.43, "h": 0.62, "ml": 0, "mr": 0, "mt": 0, "mb": 0,
                   "paras": [{"runs": [(title, HEAD, 30, True, False)], "after": 0, "before": 0, "ls": 1.0, "indent": 0}]})
    badge(s, n, "Slide number badge", ML, 0.47, 0.5, str(n))
    box(s, n, "Kicker", 1.3, 1.02, 11.43, 0.34, [P(kicker, size=14, color=MUTED, italic=True)])
    return s


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


# ---------------------------------------------------------------- theme, master and layouts
def setup(prs):
    prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
    theme_part = prs.slide_master.part.part_related_by(RT.THEME)
    th = etree.fromstring(theme_part.blob)
    a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    cs = th.find(f".//{a}clrScheme")
    cs.set("name", "Game bot detection")
    for key, val in THEME.items():
        el = cs.find(f"{a}{key}")
        for child in list(el):
            el.remove(child)
        etree.SubElement(el, f"{a}srgbClr").set("val", val)
    fs = th.find(f".//{a}fontScheme")
    fs.set("name", "Cambria-Calibri")
    fs.find(f"{a}majorFont/{a}latin").set("typeface", HEAD)
    fs.find(f"{a}minorFont/{a}latin").set("typeface", TEXT)
    theme_part._blob = etree.tostring(th, xml_declaration=True, encoding="UTF-8", standalone=True)

    # master title style: 30 pt bold, left, navy
    lvl1 = prs.slide_master._element.find(f"{qn('p:txStyles')}/{qn('p:titleStyle')}/{qn('a:lvl1pPr')}")
    lvl1.set("algn", "l")
    d = lvl1.find(qn("a:defRPr"))
    d.set("sz", "3000")
    d.set("b", "1")

    layouts = {l.name: l for l in prs.slide_layouts}
    title_only, blank = layouts["Title Only"], layouts["Blank"]
    t = title_only.placeholders[0]
    t.left, t.top, t.width, t.height = Inches(1.3), Inches(0.41), Inches(11.43), Inches(0.62)
    bp = t._element.txBody.find(qn("a:bodyPr"))
    for k, v in {"anchor": "ctr", "lIns": "0", "rIns": "0", "tIns": "0", "bIns": "0", "wrap": "square"}.items():
        bp.set(k, v)

    # footer and slide number live on the content layout, built on a scratch slide and moved over
    tmp = prs.slides.add_slide(blank)
    left = tmp.shapes.add_textbox(Inches(ML), Inches(7.02), Inches(9.6), Inches(0.3))
    left.name = "Footer"
    fill_text(left.text_frame, [P(f"CS877 · Deliverable 2 · {NAME} ({REGNO})", size=11, color=MUTED)])
    right = tmp.shapes.add_textbox(Inches(SW - ML - 2.0), Inches(7.02), Inches(2.0), Inches(0.3))
    right.name = "Slide number"
    tf = right.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    fld = etree.SubElement(p._p, qn("a:fld"))
    fld.set("id", "{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}")
    fld.set("type", "slidenum")
    rpr = etree.SubElement(fld, qn("a:rPr"))
    rpr.set("lang", "en-US")
    rpr.set("sz", "1100")
    etree.SubElement(etree.SubElement(rpr, qn("a:solidFill")), qn("a:srgbClr")).set("val", MUTED)
    etree.SubElement(fld, qn("a:t")).text = "‹#›"
    run = p.add_run()
    run.text = f" / {N_SLIDES}"
    run.font.size, run.font.color.rgb = Pt(11), rgb(MUTED)
    used = {int(e.get("id")) for e in title_only.shapes._spTree.iter(qn("p:cNvPr"))}
    for k, sp in enumerate((left, right)):
        tb = sp.text_frame
        tb.margin_left = tb.margin_right = tb.margin_top = tb.margin_bottom = 0
        sp._element.nvSpPr.cNvPr.set("id", str(max(used) + 1 + k))   # unique within the layout
        title_only.shapes._spTree.append(sp._element)
    sld_ids = prs.slides._sldIdLst
    last = list(sld_ids)[-1]
    prs.part.drop_rel(last.get(qn("r:id")))
    sld_ids.remove(last)
    return title_only, blank


# ---------------------------------------------------------------- numbers from our runs
def numbers():
    rep = pd.read_csv(RES / "reproduction_vs_paper.csv")
    st = rep[rep.model == "stack"].set_index("metric")
    seg = pd.read_csv(RES / "conformal_segments_full.csv")
    runs = pd.read_csv(RES / "conformal_runs_full.csv")
    names = ["Q1 light", "Q2", "Q3", "Q4 heavy"]

    def pick(d, method):
        d = d[(d.split == "random") & (d.method == method)]
        return d if method.startswith("paper") else d[(d.eps_h.round(4) == 0.005) & (d.eps_b.round(2) == 0.2)]

    methods = ["paper band [0.45,0.65]", "pooled CP", "segment CP"]
    seg_means = {m: (100 * pick(seg, m).groupby("segment")["false_ban_rate"].mean().reindex(names)).tolist() for m in methods}
    review = {m: 100 * pick(runs, m)["review_rate"].mean() for m in methods}
    return st, seg_means, review


def fmt_row(st, key, label, paper_txt, pct=False):
    r = st.loc[key]
    if pct:
        ours = f"{100 * r.ours_mean:.2f} ± {100 * r.ours_std:.2f}%"
        gap = f"{100 * r.abs_gap:+.2f} pt"
    else:
        ours = f"{r.ours_mean:.3f} ± {r.ours_std:.3f}"
        gap = f"{r.abs_gap:+.3f}"
    return [label, paper_txt, ours, gap.replace("-", "−"), f"{r.pct_gap:+.1f}%".replace("-", "−")], abs(r.pct_gap)


# ---------------------------------------------------------------- slides
def slide_cover(prs, blank):
    n = 1
    s = prs.slides.add_slide(blank)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(NAVY)
    box(s, n, "Course line", ML, 0.55, CW, 0.32,
        [P("CS877 Artificial Intelligence & Machine Learning  ·  Project Deliverable 2", size=13, bold=True,
           color=ORANGE_ON_DARK, caps=True, spacing=100)])
    box(s, n, "Paper title", ML, 0.98, 11.6, 1.45,
        [P("Generative AI-based approach for player behavior analysis and gray area identification",
           size=36, bold=True, color=WHITE, font=HEAD, ls=0.95)])
    box(s, n, "Paper citation", ML, 2.52, CW, 0.36,
        [P("Vinay K. & Sriram Sankaran  ·  Frontiers in Artificial Intelligence 9:1730018  ·  2026", size=16, color=ON_DARK)])
    box(s, n, "Presenter", ML, 2.9, CW, 0.36,
        [P((NAME, {"bold": True, "color": WHITE}), f"  ·  Reg. No. {REGNO}", size=16, color=ON_DARK)])
    cw = (CW - 0.6) / 3
    cards = [
        [P("Headline result we reproduce", size=12, bold=True, color=ON_DARK, caps=True, spacing=60, after=8),
         P("95.98%", size=40, bold=True, color=WHITE, font=HEAD),
         P("accuracy of the stacked RF + XGBoost + ANN → logistic-regression model", size=14, color=ON_DARK, after=10),
         P("ROC-AUC 0.915  ·  macro F1 0.90", size=18, bold=True, color=WHITE, after=8),
         P("Abstract and Table 11; public Aion data, 49,739 characters", size=12, color=ON_DARK)],
        [P("Status", size=12, bold=True, color=ON_DARK, caps=True, spacing=60, after=8),
         P("Partially reproduced", size=30, bold=True, color=ORANGE_ON_DARK, font=HEAD, after=12, ls=0.95),
         P("Accuracy, macro F1 and ROC-AUC within 1.7% of the paper over 5 seeds. PR-AUC is 11% lower, and the "
           "gray-area class is not in the public data.", size=14, color=WHITE)],
        [P("Since Deliverable 1", size=12, bold=True, color=ON_DARK, caps=True, spacing=60, after=8),
         P("From one Random Forest baseline to the paper’s full pipeline", size=18, bold=True, color=WHITE, after=10),
         P("EGBAD, CTGAN, stacked ensemble, calibration and gray zone on an RTX 3050 GPU; 5 seeds × 2 split "
           "protocols, ablations, a leakage test and first novelty results.", size=14, color=ON_DARK)],
    ]
    for i, paras in enumerate(cards):
        box(s, n, f"Card {i + 1}", ML + i * (cw + 0.3), 3.48, cw, 3.39, paras, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
            fill=NAVY2, margins=(0.28, 0.28, 0.25, 0.2), radius=0.05)
    notes(s, "Paper: Vinay K. and Sriram Sankaran, Frontiers in Artificial Intelligence, 2026. The headline result, quoted "
             "in the abstract and Table 11, is the stacked ensemble of Random Forest, XGBoost and a neural network with a "
             "logistic-regression meta-learner: 95.98% accuracy, ROC-AUC 0.915, macro F1 0.90 on the public Aion "
             "game-bot data. Status: partially reproduced. On the paper's protocol our accuracy, macro F1 and ROC-AUC "
             "are within 1.7% over five seeds; PR-AUC and bot-class recall are clearly lower, and the third class, "
             "gray-area players, is not in the public data. Since Deliverable 1, when only a Random Forest baseline "
             "existed, we built the full pipeline and ran it on the GPU with five seeds, two split protocols, ablations "
             f"and a leakage test. Code and logs: {REPO}.")


def slide_method(prs, layout):
    n = 2
    s = content_slide(prs, layout, n, "Method: anomaly scores, synthetic bots, a stacked vote",
                      "The core of the method as one pipeline, and the two equations behind it")
    steps = [("Input", "115 features", "logins, actions, party, social and network measures per character; log1p, then standardised"),
             ("EGBAD", "Anomaly score A(x)", "encoder, decoder and latent critic trained on humans only, so bots score high"),
             ("CTGAN", "Synthetic bots", "fit on training bots only and added until bots = humans; KS-filtered"),
             ("Stack", "RF · XGBoost · ANN", "out-of-fold bot probabilities feed a logistic regression"),
             ("Triage", "Calibrate, decide", "Platt scaling; p > 0.65 ban, 0.45–0.65 human review, < 0.45 clear")]
    gap = 0.42
    bw = (CW - 4 * gap) / 5
    for i, (tag, head, desc) in enumerate(steps):
        x = ML + i * (bw + gap)
        dark = tag == "EGBAD"
        box(s, n, f"Step {i + 1} {tag}", x, 1.6, bw, 2.5,
            [P(tag, size=12, bold=True, color=ORANGE_ON_DARK if dark else ORANGE_TXT, caps=True, spacing=60, after=4),
             P(head, size=16, bold=True, color=WHITE if dark else NAVY, after=6),
             P(desc, size=14, color=ON_DARK if dark else BODY)],
            shape=MSO_SHAPE.ROUNDED_RECTANGLE, fill=NAVY if dark else TINT, margins=(0.16, 0.14, 0.18, 0.12), radius=0.07)
        if i < 4:
            shape(s, MSO_SHAPE.RIGHT_ARROW, f"Arrow {i + 1}", x + bw + 0.08, 2.72, gap - 0.16, 0.26, ORANGE)

    card = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, "Equations card", ML, 4.32, CW, 2.55, WHITE, line=LINE)
    card.adjustments[0] = 0.04
    rows = [("Anomaly score · EGBAD (paper Sec. 3.3)", "A(x) = α·‖x − D(E(x))‖²/d + (1 − α)·[−log C(E(x))]",
             ["x: a character’s d = 115 scaled features", "E: encoder to a 16-number code z;  D: decoder",
              "C: probability that z came from N(0, I)", "α = 0.9: our guess; the paper gives no value"]),
            ("Meta-learner · stacked ensemble (Sec. 3.5)", "p(bot | x) = σ(w₁·p_RF + w₂·p_XGB + w₃·p_ANN + b)",
             ["p_RF, p_XGB, p_ANN: out-of-fold bot probabilities (5 folds)", "w, b: learned by the logistic-regression meta-learner",
              "σ: logistic function; Platt scaling then calibrates p"])]
    for j, (label, eq, legend) in enumerate(rows):
        y = 4.44 + j * 1.22
        box(s, n, f"Equation {j + 1}", ML + 0.25, y, 6.55, 1.08,
            [P(label, size=12, bold=True, color=ORANGE_TXT, caps=True, spacing=40, after=6),
             P(eq, size=19, color=NAVY, font=HEAD)])
        box(s, n, f"Symbols {j + 1}", 7.65, y, 4.85, 1.08, [P(t, size=14, color=BODY, after=1) for t in legend])
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(ML + 0.25), Inches(5.6), Inches(SW - ML - 0.25), Inches(5.6))
    ln.name, ln.line.width = "Divider", Pt(0.75)
    ln.line.color.rgb = rgb(LINE)
    notes(s, "Four stages. First, each of the 49,739 characters is a row of 115 behaviour features, log-transformed and "
             "standardised. Second, the anomaly model: an encoder E compresses a player to a 16-number code z, a decoder D "
             "rebuilds the player, and a critic C checks whether z looks like a sample from a standard normal. It is "
             "trained only on humans, so a bot reconstructs badly or lands in an odd part of the code space and A(x) goes "
             "up; A(x) and its two parts become three extra features. Third, CTGAN learns the real training bots and "
             "generates synthetic ones until the classes are balanced, only inside the training part. Fourth, Random "
             "Forest, XGBoost and a 128-64 neural net each give a bot probability, and a logistic regression learns how "
             "much to trust each. Platt scaling calibrates it; the paper sends 0.45 to 0.65 to a human. Where the loss "
             "is computed: ANN cross-entropy at pipeline.py line 239; EGBAD losses at lines 122 to 128.")


def slide_results(prs, layout, st):
    n = 3
    s = content_slide(prs, layout, n, "Close on accuracy and ROC-AUC, short on PR-AUC",
                      "Paper vs ours: same metric, same dataset, same split protocol (stratified, 20% test); mean ± SD over 5 seeds")
    rows = [fmt_row(st, "accuracy", "Accuracy", "95.98%", pct=True), fmt_row(st, "macro_precision", "Precision (macro)", "0.94"),
            fmt_row(st, "macro_recall", "Recall (macro)", "0.91"), fmt_row(st, "macro_f1", "F1 (macro)", "0.90"),
            fmt_row(st, "roc_auc", "ROC-AUC", "0.915"), fmt_row(st, "pr_auc", "PR-AUC", "0.906")]
    widths = [2.15, 1.05, 2.05, 1.2, 1.15]
    tw = sum(widths)
    gs = s.shapes.add_table(len(rows) + 1, 5, Inches(ML), Inches(1.6), Inches(tw), Inches(0.38 * (len(rows) + 1)))
    gs.name = "Results table"
    tbl = gs.table
    tbl.first_row, tbl.horz_banding = True, False
    for j, w in enumerate(widths):
        tbl.columns[j].width = Inches(w)
    header = ["Proposed model", "Paper", "Ours, 5 seeds", "Gap", "Gap %"]
    for i in range(len(rows) + 1):
        tbl.rows[i].height = Inches(0.38)
        for j in range(5):
            c = tbl.cell(i, j)
            c.margin_left, c.margin_right, c.margin_top, c.margin_bottom = Inches(0.1), Inches(0.08), Inches(0.03), Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = rgb(NAVY)
                fill_text(c.text_frame, [P(header[j], size=14, bold=True, color=WHITE)])
            else:
                vals, pct = rows[i - 1]
                c.fill.fore_color.rgb = rgb(TINT if i % 2 == 0 else WHITE)
                far = pct > 5 and j >= 3
                fill_text(c.text_frame, [P(vals[j], size=14, color=ORANGE_TXT if far else NAVY, bold=(j == 0 or far))])
            CHECKS.append({"slide": n, "name": f"cell {i},{j}", "w": widths[j], "h": 0.38, "ml": 0.1, "mr": 0.08, "mt": 0.03,
                           "mb": 0.03, "paras": [{"runs": [(header[j] if i == 0 else rows[i - 1][0][j], TEXT, 14, True, False)],
                                                  "after": 0, "before": 0, "ls": 1.0, "indent": 0}]})
    sd = {k: abs(st.loc[k].gap_in_seed_sd) for k in ("roc_auc", "accuracy", "pr_auc")}
    box(s, n, "Table note", ML, 4.33, tw, 0.5,
        [P(f"Gap in seed SDs: ROC-AUC {sd['roc_auc']:.1f} (within run-to-run noise), accuracy {sd['accuracy']:.1f}, PR-AUC "
           f"{sd['pr_auc']:.1f}. P, R, F1 macro-averaged, as the abstract’s “macro F1”; bot class alone: recall 0.72, F1 0.80.",
           size=12, color=MUTED)])
    pic = s.shapes.add_picture(str(ROOT / "screenshots" / "headline_log_tail_slide.png"), Inches(ML), Inches(4.93), width=Inches(tw))
    pic.name = "Run log screenshot"
    pic.line.color.rgb = rgb(LINE)
    pic._element.nvPicPr.cNvPr.set("descr", "Terminal screenshot of the end of our run log, every line stamped 2026-11-26 "
                                   "19:26:44, with per-model metrics and 'Run finished (elapsed 52.1 min, no errors)'.")
    y_cap = 4.93 + tw * 139 / 935 + 0.08
    box(s, n, "Screenshot caption", ML, y_cap, tw, 0.55,
        [P(("Our run log", {"bold": True}), ", terminal, 26 Nov 2026: logs/headline_20261126_183437.log, 18:34:37–19:26:44 on an "
           "RTX 3050, no errors. Last block shown: plain stack, account-grouped split, seed 4.", size=12, color=MUTED)])
    diffs = ["Labels: 2 classes, 6,250 bots (public data); paper: 3 classes with 1,969 gray-area",
             "Features: 115 public ones; the paper says 65",
             "Split: 70 / 10 / 20, with 10% held out for calibration; paper: 80 / 20",
             "CTGAN: 100 epochs (paper: not stated), values snapped to observed ones, KS ≤ 0.20",
             "EGBAD 16-d code, α = 0.9; RF 100 trees; XGBoost 500 trees, depth 6: all guessed",
             "log1p before scaling; RTX 3050 GPU, the paper used a CPU",
             "Full scale: more CTGAN epochs should not close the gap, since dropping CTGAN raises PR-AUC"]
    box(s, n, "Setup differences", ML + tw + 0.35, 1.6, CW - tw - 0.35, 5.27,
        [P("How our setup differs", size=16, bold=True, color=NAVY, after=8)] + [P(d, size=14, bullet=True, after=6) for d in diffs],
        shape=MSO_SHAPE.ROUNDED_RECTANGLE, fill=TINT, margins=(0.25, 0.22, 0.22, 0.15), radius=0.04)
    notes(s, "Same metric, same dataset, same protocol: a stratified split with 20% test, five seeds; the table shows mean "
             "and standard deviation. The paper never says how precision, recall and F1 are averaged; its abstract calls "
             "the F1 macro, so we compare macro averages. For the bot class alone our recall is 0.72 and F1 0.80. The "
             "ROC-AUC gap is 1.4 seed standard deviations, within run-to-run noise; accuracy and F1 gaps are about 3, "
             "real but small. PR-AUC is 11% lower and is the one clear miss. The screenshot is the end of our own "
             "headline log in the terminal; every line carries the date and time. Differences are listed on the right. "
             "A full-scale run with 300 CTGAN epochs is not expected to help: the ablation shows CTGAN itself lowers PR-AUC.")


def slide_mismatches(prs, layout):
    n = 4
    s = content_slide(prs, layout, n, "Four gaps, each diagnosed",
                      "For each gap: what happened, what we think caused it, what we tried, and what came of it")
    cols = ["What happened", "Likely cause", "What we tried", "What came of it"]
    widths = [2.5, 2.95, 2.25, 3.08]          # 1.35 in + widths + 3 gaps = card's inner right edge (12.58 in)
    x0, cg = 1.35, 0.15
    rows = [["Bot recall 0.72 and PR-AUC 0.81; the paper reports 0.91 and 0.906",
             "The paper never says how P, R, F1 are averaged; its F1 0.90 is not the harmonic mean of its P 0.94 and R 0.91 (0.925)",
             "Scored both readings: macro average and bot class only",
             "Macro F1 0.885 vs 0.90 is close; PR-AUC stays 0.10 short. Gray-area labels are not public"],
            ["The paper’s additions lower the score: PR-AUC 0.807 with them, 0.845 without",
             "Synthetic bots are easy to fit; the meta-learner then over-trusts the Random Forest",
             "Ablations over 3 seeds: drop CTGAN, drop EGBAD; vary how many CTGAN rows",
             "No CTGAN: PR-AUC 0.847. EGBAD adds ≈ 0 (alone: ROC-AUC 0.76). PR-AUC drops only at full 1:1 balance"],
            ["Could leakage explain the paper’s higher numbers?",
             "The paper “combined” real and synthetic data; the split order is not stated",
             "Fit CTGAN on all bots, mix in, then split",
             "ROC-AUC 0.987, PR-AUC 0.992: this leak overshoots the paper, so it is not the whole story"],
            ["59.5% of test characters share an account with training characters",
             "10,701 accounts own several characters; labels are per account",
             "Split by account instead (stratified group split)",
             "ROC-AUC 0.896 vs 0.904: a small optimistic bias, about one seed SD"]]
    for j, c in enumerate(cols):
        box(s, n, f"Header {c}", x0 + sum(widths[:j]) + j * cg, 1.55, widths[j], 0.3,
            [P(c, size=12, bold=True, color=MUTED, caps=True, spacing=60)])
    # row heights from the measured text
    need = []
    for r in rows:
        hs = [measure([{"runs": [(t, TEXT, 14, j == 0, False)], "after": 0, "before": 0, "ls": 1.0, "indent": 0}],
                      widths[j] * 72)[0] for j, t in enumerate(r)]
        need.append(max(hs) / 72 + 0.26)
    y, avail = 1.92, 6.88 - 1.92 - 0.12 * (len(rows) - 1)
    scale = max(1.0, avail / sum(need)) if sum(need) < avail else 1.0
    for i, r in enumerate(rows):
        h = need[i] * scale if sum(need) < avail else need[i]
        shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, f"Row {i + 1} card", ML, y, CW, h, TINT).adjustments[0] = 0.08
        badge(s, n, f"Row {i + 1} badge", ML + 0.17, y + h / 2 - 0.22, 0.44, str(i + 1), size=15)
        for j, t in enumerate(r):
            box(s, n, f"Row {i + 1} {cols[j]}", x0 + sum(widths[:j]) + j * cg, y + 0.1, widths[j], h - 0.2,
                [P(t, size=14, color=NAVY if j == 0 else BODY, bold=(j == 0))], anchor=MSO_ANCHOR.MIDDLE)
        y += h + 0.12
    if y - 0.12 > 6.9:
        print(f"  ! slide {n}: rows end at {y - 0.12:.2f} in, past the footer line")
    notes(s, "One: bot-class recall and PR-AUC are well below the paper. The paper does not say how it averages precision, "
             "recall and F1, and its own numbers are inconsistent: F1 0.90 is not the harmonic mean of 0.94 and 0.91. Read as "
             "macro averages we are within 1.7%; PR-AUC still misses by 0.10. Two: CTGAN and EGBAD made our model worse. "
             "Dropping CTGAN raises PR-AUC from 0.807 to 0.847; dropping EGBAD changes nothing. In seed 0 the meta-learner "
             "put weight 12.8 on the Random Forest and minus 5.6 on XGBoost. The CTGAN sweep shows PR-AUC flat up to half "
             "the bot-human gap and falling only at full balance, the paper's setting. Three: generating synthetic bots "
             "before the split inflates everything far past the paper, so that leak is not the explanation alone. Four: "
             "59.5% of test characters share an account with a training character; splitting by account costs about one "
             "seed standard deviation.")


def add_cap_line(chart, value, categories, name):
    plot_area = chart._chartSpace.find(qn("c:chart")).find(qn("c:plotArea"))
    bar = plot_area.find(qn("c:barChart"))
    ax = [e.get("val") for e in bar.findall(qn("c:axId"))]
    pts = "".join(f'<c:pt idx="{i}"><c:v>{c}</c:v></c:pt>' for i, c in enumerate(categories))
    vals = "".join(f'<c:pt idx="{i}"><c:v>{value}</c:v></c:pt>' for i in range(len(categories)))
    xml = (f'<c:lineChart xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
           f'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><c:grouping val="standard"/><c:varyColors val="0"/>'
           f'<c:ser><c:idx val="3"/><c:order val="3"/><c:tx><c:v>{name}</c:v></c:tx>'
           f'<c:spPr><a:ln w="28575" cap="rnd"><a:solidFill><a:srgbClr val="{NAVY}"/></a:solidFill><a:prstDash val="dash"/></a:ln></c:spPr>'
           f'<c:marker><c:symbol val="none"/></c:marker>'
           f'<c:cat><c:strLit><c:ptCount val="{len(categories)}"/>{pts}</c:strLit></c:cat>'
           f'<c:val><c:numLit><c:formatCode>General</c:formatCode><c:ptCount val="{len(categories)}"/>{vals}</c:numLit></c:val>'
           f'<c:smooth val="0"/></c:ser><c:marker val="1"/><c:axId val="{ax[0]}"/><c:axId val="{ax[1]}"/></c:lineChart>')
    bar.addnext(etree.fromstring(xml))


def slide_novelty(prs, layout, seg_means, review):
    n = 5
    s = content_slide(prs, layout, n, "Novelty: cap false bans in every player segment",
                      "Implemented novelty with a preliminary result, against our reproduced baseline and the paper’s gray-zone rule")
    paper, pooled, ours = (seg_means[m] for m in ["paper band [0.45,0.65]", "pooled CP", "segment CP"])
    blocks = [("Problem", f"The paper’s fixed 0.45–0.65 band auto-bans {paper[3]:.2f}% of innocent heavy players but "
                          f"{paper[0]:.2f}% of light ones, and bounds neither."),
              ("Hypothesis", "A ban threshold set per playtime segment by split conformal prediction keeps every "
                             "segment under a cap ε, at a modest review cost."),
              ("Experiment", "Reproduced stack; 10% calibration split; ε = 0.5% per segment, missed bots ≤ 20%; 5 seeds. "
                             "Metric: innocent players auto-banned per segment."),
              ("Result", f"Every segment {min(ours):.2f}–{max(ours):.2f}%, under the cap. Review load rises from "
                         f"{review['pooled CP']:.1f}% to {review['segment CP']:.1f}%.")]
    paras = []
    for k, (label, text) in enumerate(blocks):
        paras.append(P(label, size=12, bold=True, color=ORANGE_TXT, caps=True, spacing=60, after=2))
        paras.append(P(text, size=14, color=NAVY if label == "Result" else BODY, bold=(label == "Result"),
                       after=0 if k == len(blocks) - 1 else 7))
    box(s, n, "Novelty text", ML, 1.55, 5.25, 3.85, paras)

    cats = ["Light (Q1)", "Q2", "Q3", "Heavy (Q4)"]
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series(f"Paper’s fixed band (review {review['paper band [0.45,0.65]']:.1f}%)", [round(v, 2) for v in paper])
    cd.add_series(f"Class-conditional CP (review {review['pooled CP']:.1f}%)", [round(v, 2) for v in pooled])
    cd.add_series(f"Ours: per-segment CP (review {review['segment CP']:.1f}%)", [round(v, 2) for v in ours])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(6.1), Inches(1.5), Inches(SW - ML - 6.1), Inches(3.95), cd)
    gf.name = "False-ban chart"
    ch = gf.chart
    ch.font.size, ch.font.name = Pt(11), TEXT
    ch.font.color.rgb = rgb(BODY)
    ch.has_title = True
    ch.chart_title.text_frame.text = "Innocent players auto-banned (%), mean of 5 seeds"
    tp = ch.chart_title.text_frame.paragraphs[0]
    tp.runs[0].font.size, tp.runs[0].font.bold = Pt(13), True
    tp.runs[0].font.color.rgb = rgb(NAVY)
    ch.has_legend = True
    ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
    ch.legend.font.size = Pt(11)
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 55, -5
    for ser, col in zip(plot.series, [GRAYBAR, BLUE, ORANGE]):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(col)
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = "0.00", False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(10)
    dl.font.color.rgb = rgb(NAVY)
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = 0, 3.0, 0.5
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb("E2E6EE")
    va.tick_labels.number_format, va.tick_labels.number_format_is_linked = '0.0"%"', False
    va.tick_labels.font.size = Pt(11)
    va.format.line.fill.background()
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(12)
    ca.format.line.color.rgb = rgb(LINE)
    add_cap_line(ch, 0.5, cats, "Cap ε = 0.5% per segment")

    cw = (CW - 0.3) / 2
    related = [("Singh et al. 2026 · arXiv 2607.27143",
                "Class-conditional conformal sets with deferral to humans; per-class guarantees only, no game data. "
                "Ours adds a per-segment cap."),
               ("Son & Kim 2025 · arXiv 2508.20578",
                "Human-AI MMORPG bot review (NCSOFT); no bound on false bans, no labelled evaluation. "
                "Ours gives a finite-sample bound on ban-list labels.")]
    for i, (head, text) in enumerate(related):
        box(s, n, f"Related work {i + 1}", ML + i * (cw + 0.3), 5.58, cw, 1.29,
            [P(("Closest work  ·  ", {"color": ORANGE_TXT}), head, size=14, bold=True, color=NAVY, after=4),
             P(text, size=14, color=BODY)],
            shape=MSO_SHAPE.ROUNDED_RECTANGLE, fill=TINT, margins=(0.22, 0.2, 0.1, 0.07), radius=0.08)
    notes(s, "The paper's contribution is the gray zone: send uncertain players to a human. But its band, 0.45 to 0.65, is "
             "hand-picked. On our model it sends only 0.8% of players to review, against the paper's 6.8%, and it "
             "auto-bans 2.5% of innocent heavy players against 0.09% of light ones. Our change: the moderator sets a cap, "
             "here 0.5% of innocent players auto-banned, and split conformal prediction turns it into a threshold per "
             "playtime segment: the ceiling of (n+1)(1-epsilon)-th smallest bot score among the n calibration humans of "
             "that segment. If calibration and test players are exchangeable, the expected false-ban rate in each segment "
             "is at most epsilon. Over five seeds every segment stays at 0.29 to 0.44%, on both split protocols. "
             "Class-conditional conformal prediction, the closest published method, still bans 1.17% of heavy players "
             "because it uses one threshold for everyone. The price is review load, 10.1% instead of 7.3%, mostly heavy "
             "players. Code: conformal_triage.py.")


def slide_plan(prs, layout):
    n = 6
    s = content_slide(prs, layout, n, "Next plan: nine days to the 5 December deadline",
                      "The reproduction is done; the remaining time goes to the novelty study and the write-up")
    steps = [("27–29 Nov", "Widen the novelty study: segments by level and account size as well as playtime; caps ε from 0.1% to 2%",
              "Curve of review load vs worst-segment false bans, 10 seeds, both splits"),
             ("29 Nov–1 Dec", "Stronger baselines: conformal risk control and a per-segment tuned fixed band",
              "Same review budget: which method keeps every segment under its cap"),
             ("1–3 Dec", "Explain the flags: SHAP on false bans per segment; isotonic vs Platt calibration",
              "Top features behind false bans, per segment"),
             ("3–4 Dec", "Final report; the GitHub repository gets a one-command rerun of every result",
              "A fresh clone reproduces every number on these slides"),
             ("5 Dec", "Submit the project", "Report, code and logs on LMS")]
    colw = CW / len(steps)
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(ML + colw / 2), Inches(2.22), Inches(SW - ML - colw / 2), Inches(2.22))
    ln.name, ln.line.width = "Timeline", Pt(2.25)
    ln.line.color.rgb = rgb(LINE)
    for i, (when, work, done) in enumerate(steps):
        cx = ML + colw * (i + 0.5)
        box(s, n, f"Date {i + 1}", cx - colw / 2, 1.55, colw, 0.36, [P(when, size=15, bold=True, color=NAVY, align=PP_ALIGN.CENTER)])
        badge(s, n, f"Milestone {i + 1}", cx - 0.22, 2.0, 0.44, str(i + 1), fill=NAVY if i == len(steps) - 1 else ORANGE, size=14)
        box(s, n, f"Milestone {i + 1} card", cx - colw / 2 + 0.08, 2.62, colw - 0.16, 3.3,
            [P(work, size=14, color=NAVY, after=12), P("Done when", size=11, bold=True, color=ORANGE_TXT, caps=True, spacing=60, after=3),
             P(done, size=14, color=BODY, italic=True)],
            shape=MSO_SHAPE.ROUNDED_RECTANGLE, fill=TINT, margins=(0.18, 0.15, 0.2, 0.12), radius=0.06)
    box(s, n, "Risks and repo", ML, 6.1, CW, 0.78,
        [P(("Risk: ", {"bold": True, "color": NAVY}), "a 0.5% cap needs about 200 calibration humans per segment, so finer "
           "segments cost calibration data; the 3-class gray-area labels stay unavailable.", size=14, color=BODY, after=4),
         P(("Code and logs: ", {"bold": True, "color": NAVY}), (REPO, {"color": BLUE, "link": "https://" + REPO}), size=14, color=BODY)])
    notes(s, "The reproduction is done; the remaining nine days go to the novelty. First, widen the segment definitions "
             "beyond playtime, because a guarantee for one arbitrary split of players is weak evidence. Second, compare "
             "against two stronger baselines: conformal risk control, which bounds an expected loss rather than a "
             "per-segment rate, and a fixed band tuned per segment, which can hit the targets on average but has no "
             "guarantee. Third, SHAP on the false bans to explain why heavy players are flagged more. Last, the write-up "
             f"and a repository a fresh clone can rerun; the code is already public at {REPO}. Main risk: sample size.")


def main():
    prs = Presentation()
    title_only, blank = setup(prs)
    prs.core_properties.title = "CS877 Deliverable 2: Reproduction status"
    prs.core_properties.author = NAME
    st, seg_means, review = numbers()
    slide_cover(prs, blank)
    slide_method(prs, title_only)
    slide_results(prs, title_only, st)
    slide_mismatches(prs, title_only)
    slide_novelty(prs, title_only, seg_means, review)
    slide_plan(prs, title_only)
    prs.save(OUT)
    print(f"saved {OUT.name} ({len(prs.slides)} slides)")
    check_all()


if __name__ == "__main__":
    main()
