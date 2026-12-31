"""Build slides/belief_states_slides.pptx from the figure crops in slides/img.

    python slides/make_slides.py
"""
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
IMG = HERE / "img"
BLACK = RGBColor(0x1A, 0x1A, 0x1A)
GREY = RGBColor(0x66, 0x66, 0x66)
LINE = RGBColor(0xB0, 0xB0, 0xB0)
FONT = "Arial"
W, H = 13.333, 7.5
LEFT = 0.7

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
TITLE_ONLY = prs.slide_layouts[5]
number = 0


def style(run, size, bold=False, color=BLACK, italic=False):
    run.font.name, run.font.size, run.font.bold = FONT, Pt(size), bold
    run.font.italic = italic
    run.font.color.rgb = color


def slide(title, notes=""):
    global number
    number += 1
    s = prs.slides.add_slide(TITLE_ONLY)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(LEFT), Inches(0.45), Inches(W - 2 * LEFT), Inches(1.0)
    tf = t.text_frame
    tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.TOP
    tf.text = title
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    style(p.runs[0], 28, bold=True)
    if number > 1:
        text(s, str(number), W - 1.2, H - 0.55, 0.6, 0.3, size=11, color=GREY, align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def text(s, body, x, y, w, h, size=18, color=BLACK, align=PP_ALIGN.LEFT, bullets=False, gap=10,
         italic=False):
    """A text box. `body` is a string or a list of paragraphs."""
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paragraphs = [body] if isinstance(body, str) else body
    for i, line in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(gap)
        r = p.add_run()
        r.text = ("\u2022  " + line) if bullets else line
        style(r, size, color=color, italic=italic)
    return box


def image(s, name, x, y, w=None, h=None):
    """Place an image inside the box (x, y, w, h), keeping its aspect ratio."""
    path = IMG / name
    iw, ih = Image.open(path).size
    if w and h:
        scale = min(w / iw, h / ih)
    else:
        scale = (w / iw) if w else (h / ih)
    pw, ph = iw * scale, ih * scale
    px = x + ((w - pw) / 2 if w else 0)
    s.shapes.add_picture(str(path), Inches(px), Inches(y), Inches(pw), Inches(ph))
    return pw, ph


def table(s, rows, x, y, w, col_widths, size=15, row_h=0.45):
    shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                               Inches(row_h * len(rows)))
    tbl = shape.table
    # No banding and no fill: the built-in style is replaced by plain cells.
    tblPr = shape._element.graphic.graphicData.tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    style_id = tblPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}tableStyleId")
    if style_id is not None:
        style_id.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # No Style, Table Grid
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, value in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.background()
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.1)
            cell.margin_top = cell.margin_bottom = Inches(0.05)
            tf = cell.text_frame
            tf.word_wrap = True
            tf.text = value
            style(tf.paragraphs[0].runs[0], size, bold=(i == 0))
    return shape


def box(s, label, x, y, w, h, size=15):
    b = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.background()
    b.line.color.rgb = LINE
    b.line.width = Pt(1)
    b.shadow.inherit = False
    tf = b.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.text = label
    for i, p in enumerate(tf.paragraphs):
        p.alignment = PP_ALIGN.CENTER
        for r in p.runs:
            style(r, size, bold=(i == 0 and len(tf.paragraphs) > 1))
    return b


def arrow(s, x1, y, x2):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y), Inches(x2), Inches(y))
    c.line.color.rgb = GREY
    c.line.width = Pt(1.25)
    ln = c.line._get_or_add_ln()
    tail = ln.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd",
                          {"type": "triangle"})
    ln.append(tail)


TRAIN = RGBColor(0x33, 0x33, 0x33)
TEST = RGBColor(0xD0, 0xD0, 0xD0)
MID = RGBColor(0x8C, 0x8C, 0x8C)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def lead(s, sentence, y=1.5, h=0.9, size=20):
    """The finding or purpose of the slide, in one or two sentences below the title."""
    return text(s, sentence, LEFT, y, W - 2 * LEFT, h, size=size)


def note(s, sentence, x, y, w, h=0.6, size=16, color=GREY, align=PP_ALIGN.LEFT):
    return text(s, sentence, x, y, w, h, size=size, color=color, align=align)


def line(s, x1, y1, x2, y2, head=True, dashed=False, both=False, color=GREY):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2),
                               Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(1.25)
    ln = c.line._get_or_add_ln()
    if dashed:
        ln.append(ln.makeelement(A_NS + "prstDash", {"val": "dash"}))
    if both:
        ln.append(ln.makeelement(A_NS + "headEnd", {"type": "triangle"}))
    if head or both:
        ln.append(ln.makeelement(A_NS + "tailEnd", {"type": "triangle"}))
    return c


def dashed_box(s, label, x, y, w, h, size=15):
    b = box(s, label, x, y, w, h, size=size)
    ln = b.line._get_or_add_ln()
    ln.append(ln.makeelement(A_NS + "prstDash", {"val": "dash"}))
    for r in b.text_frame.paragraphs[0].runs:
        r.font.color.rgb = GREY
    return b


def circle(s, label, x, y, d, size=14):
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.background()
    c.line.color.rgb = TRAIN
    c.line.width = Pt(1.25)
    c.shadow.inherit = False
    tf = c.text_frame
    tf.margin_left = tf.margin_right = 0
    tf.text = label
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    style(tf.paragraphs[0].runs[0], size)
    return c


def cells(s, colors, x, y, w, h):
    """A row of equal cells, one per group of positions."""
    cw = w / len(colors)
    for i, c in enumerate(colors):
        r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + i * cw), Inches(y), Inches(cw),
                               Inches(h))
        r.fill.solid()
        r.fill.fore_color.rgb = c
        r.line.color.rgb = WHITE
        r.line.width = Pt(0.5)
        r.shadow.inherit = False


def swatch(s, color, label, x, y):
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + 0.04), Inches(0.28),
                           Inches(0.2))
    r.fill.solid()
    r.fill.fore_color.rgb = color
    r.line.color.rgb = LINE
    r.line.width = Pt(0.75)
    r.shadow.inherit = False
    text(s, label, x + 0.38, y, 2.6, 0.3, size=14, color=GREY)


def chain(s, labels, y, bw, bh, gap=0.5, x0=LEFT, size=16):
    """Boxes in a row joined by arrows. Returns the left edge of each box."""
    xs = [x0 + i * (bw + gap) for i in range(len(labels))]
    for x, label in zip(xs, labels):
        box(s, label, x, y, bw, bh, size=size)
    for x in xs[:-1]:
        line(s, x + bw + 0.05, y + bh / 2, x + bw + gap - 0.05, y + bh / 2)
    return xs


# 1. Title -----------------------------------------------------------------------------------
s = prs.slides.add_slide(prs.slide_layouts[6])
number += 1
text(s, "Reproduction of belief state geometry in context on Qwen3.5-4B", LEFT, 2.3,
     W - 2 * LEFT, 1.2, size=34)
s.shapes[-1].text_frame.paragraphs[0].runs[0].font.bold = True
text(s, ["Balcells et al. (2026), Large Language Models Develop Belief State Geometry "
         "In-Context, arXiv:2609.17376"], LEFT, 3.75, W - 2 * LEFT, 1.0, size=20)
text(s, ["Shouvik Majumder", "GEAR final project, January 2027"], LEFT, 5.3, W - 2 * LEFT, 1.0,
     size=18, color=GREY, gap=4)

# 2. Problem ---------------------------------------------------------------------------------
s = slide("In-context learning and its internal representation",
          "A pretrained language model can learn a pattern from its prompt, with no change of "
          "its weights. This is in-context learning. The behaviour is well characterized, and "
          "the representations inside the model that produce it are poorly understood. One "
          "theory describes in-context learning as Bayesian inference: the model infers the "
          "process that generated the prompt and predicts from this inference (Xie et al. "
          "2022). A test of this theory inside the model needs a process for which the correct "
          "inference is known exactly at every position of the prompt.")
lead(s, "A language model learns patterns from its prompt. The internal representation that "
        "supports this ability is poorly understood.")
bw, bh, by = 2.6, 1.1, 3.1
xs = chain(s, ["Hidden process", "Prompt", "Language model", "Prediction of the next token"],
           by, bw, bh, gap=0.51, size=17)
dashed_box(s, "Inference about the hidden process", xs[2], by + bh + 0.55, bw, 0.9)
line(s, xs[2] + bw / 2, by + bh + 0.05, xs[2] + bw / 2, by + bh + 0.5, dashed=True)
note(s, "One theory describes in-context learning as Bayesian inference about the process that "
        "generated the prompt (Xie et al. 2022).", LEFT, 6.1, W - 2 * LEFT, size=18, color=BLACK)

# 3. HMM and belief state --------------------------------------------------------------------
s = slide("Hidden Markov models and belief states",
          "A hidden Markov model moves between a small number of hidden states and emits one "
          "letter at each step. Only the letters are observed. The belief state at a position "
          "is the probability of each hidden state given the letters up to that position. It "
          "follows from Bayes' rule, so the correct inference is known exactly, and it gives "
          "the optimal prediction of the next letter. The figure shows 60 letters of one "
          "sequence with the true hidden state as a coloured bar and the belief state below, "
          "and the belief states of 5,000 positions in a triangle. Each corner of the triangle "
          "is certainty about one state.")
lead(s, "The belief state is the probability of each hidden state given the letters so far. "
        "It is the correct inference, and it is known exactly.")
d = 0.8
cx, cy = 1.55, 2.95
pos = {"s0": (cx - 0.1, cy + 1.25), "s1": (cx + 1.7, cy + 1.25), "s2": (cx + 0.8, cy)}
for name, (x, y) in pos.items():
    circle(s, name, x, y, d)
line(s, pos["s0"][0] + d, pos["s0"][1] + d / 2, pos["s1"][0], pos["s1"][1] + d / 2, both=True)
line(s, pos["s0"][0] + d * 0.75, pos["s0"][1] + 0.05, pos["s2"][0] + d * 0.2, pos["s2"][1] + d * 0.95,
     both=True)
line(s, pos["s1"][0] + d * 0.25, pos["s1"][1] + 0.05, pos["s2"][0] + d * 0.8, pos["s2"][1] + d * 0.95,
     both=True)
note(s, "hidden states", cx - 0.4, cy - 0.45, 3.2, align=PP_ALIGN.CENTER)
line(s, cx + 1.2, cy + 2.2, cx + 1.2, cy + 2.75)
box(s, "F Q Q F F Q V F ...", cx - 0.4, cy + 2.8, 3.2, 0.6, size=17)
note(s, "letters (observed)", cx - 0.4, cy + 3.45, 3.2, align=PP_ALIGN.CENTER)
image(s, "mess3_belief.png", 5.0, 2.75, w=W - 5.0 - LEFT)
note(s, "Belief state along 60 letters (left) and at 5,000 positions (right). Each corner of "
        "the triangle is certainty about one state.", 5.0, 5.75, W - 5.0 - LEFT)

# 4. Claims and significance -----------------------------------------------------------------
s = slide("Prediction of the theory and claims of Balcells et al.",
          "Computational mechanics predicts that a system that predicts an HMM optimally "
          "represents the belief state. Shai et al. (2024) found the belief state linearly "
          "encoded in the residual stream of small transformers trained on HMM data. Balcells "
          "et al. (2026) tested the prediction on six pretrained language models with 2 to 9 "
          "billion parameters and no fine-tuning. Three of the four HMM families were designed "
          "for the study. They reported R squared of 0.83 to 0.99, and that edits of the "
          "representation change the predictions. The authors conclude that this is evidence, "
          "at the level of representations, that in-context learning approximates Bayesian "
          "prediction. My reason for choosing the paper is alignment: the model holds an "
          "estimate of a variable that appears neither in its input nor in its output, and "
          "monitoring what a model believes requires methods that read such an estimate and "
          "test whether the model uses it.")
bw, bh, by = 3.7, 1.6, 1.75
xs = chain(s, [
    "Theory\nOptimal prediction of an HMM requires the belief state",
    "Shai et al. (2024)\nFound in small transformers trained on HMM data",
    "Balcells et al. (2026)\nFound in six pretrained language models, from the prompt alone",
], by, bw, bh, gap=0.42, size=17)
text(s, "Significance", LEFT, 4.0, 5, 0.4, size=16, color=GREY)
text(s, [
    "For in-context learning, the result is evidence in the representations for Bayesian "
    "inference about the process behind the prompt (conclusion of the authors).",
    "For alignment, the model holds a belief that appears neither in its input nor in its "
    "output, and this belief can be read and tested (my reason for choosing the paper).",
], LEFT, 4.5, W - 2 * LEFT, 2.4, size=20, bullets=True, gap=14)

# 5. Aim and design --------------------------------------------------------------------------
s = slide("Aim and design of the reproduction",
          "I tested whether the three results hold on Qwen3.5-4B with independent code, new "
          "sequences, and stricter controls for the probe. Each step answers an objection to "
          "the step before it. The input is 20,000 letters sampled from one HMM, one token per "
          "letter, with no instruction and no fine-tuning. There are 40 HMMs in four families "
          "(Mess3, Arch, Wing, and Strata), 10 sequences per HMM, and all measurements use the "
          "last 5,000 positions. The criterion for each claim was fixed before the runs.")
lead(s, "Three results of the paper, tested on Qwen3.5-4B with independent code, new "
        "sequences, and stricter controls.")
bw, bh, by = 3.7, 1.35, 2.85
steps = [
    ("Step 1: behaviour\nThe model predicts the next letter from the context",
     "Without accurate prediction there is no inference to explain."),
    ("Step 2: representation\nThe belief state is linearly decodable from the activations",
     "A rule on the last few letters can also predict accurately."),
    ("Step 3: use\nAn edit of the belief state changes the prediction",
     "A readout shows only that the belief state can be read."),
]
xs = chain(s, [a for a, _ in steps], by, bw, bh, gap=0.42, size=17)
for x, (_, reason) in zip(xs, steps):
    note(s, reason, x, by + bh + 0.15, bw, 0.9)
box(s, "F Q V F Q Q F V V Q ...", LEFT, 5.75, 3.7, 0.65, size=17)
note(s, "The input is 20,000 letters from one HMM, with no instruction and no fine-tuning. "
        "There are 40 HMMs and 10 sequences per HMM.", LEFT + 4.1, 5.8, W - 2 * LEFT - 4.1)

# 6. Step 1 ----------------------------------------------------------------------------------
s = slide("Step 1, behaviour: prediction of the next letter",
          "The error of a prediction is its KL divergence from the true next-letter "
          "probabilities, and it is 0 for a perfect prediction. Each grey line is one HMM and "
          "shows the error of an ideal observer that knows the HMM and remembers only the last "
          "k letters. Each blue point is the model on one HMM, placed at the k with the same "
          "error. The model was more accurate than the observer of one letter on all 40 HMMs, "
          "with a median of 3.5 to 4.2 letters per family. Equal accuracy can come from "
          "different computations, so step 2 examines the activations.")
lead(s, "Qwen3.5-4B predicted as accurately as an ideal observer that remembers about 4 "
        "letters, on all 40 HMMs.", h=0.5)
image(s, "use_a.png", 1.6, 2.45, h=4.65)
swatch(s, TEST, "", 6.2, 3.0)
note(s, "Ideal observer that remembers the last k letters, one line per HMM", 6.65, 2.95, 5.6,
     size=18, color=BLACK)
c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(6.25), Inches(4.1), Inches(0.2), Inches(0.2))
c.fill.solid()
c.fill.fore_color.rgb = RGBColor(0x2A, 0x78, 0xD6)
c.line.fill.background()
c.shadow.inherit = False
note(s, "Qwen3.5-4B on one HMM", 6.65, 4.02, 5.6, size=18, color=BLACK)
note(s, "Accuracy does not identify the computation. Step 2 examines the activations.", 6.2,
     5.6, 6.3, size=18)

# 7. Step 2, picture -------------------------------------------------------------------------
s = slide("Step 2, representation: readout of the belief state",
          "The residual stream is the vector of 2,560 numbers per position that each layer of "
          "the model reads and updates. A linear probe is a least-squares linear map from this "
          "vector to the belief state, fit on one part of the positions and evaluated on the "
          "rest. The top row shows the true belief states of 2,500 test positions of one "
          "sequence per family, and the bottom row shows the belief states decoded by the "
          "probe. The model never received the hidden states. The median R squared per family "
          "was 0.89 to 0.995, within 0.02 of the paper.")
lead(s, "A linear map from the activations of Qwen3.5-4B recovered the belief states of all "
        "four HMM families.", h=0.5)
image(s, "readout_ab.png", LEFT, 2.5, h=4.55)
x2 = 8.0
box(s, "Residual stream at one layer (2,560 numbers per position)", x2, 2.5, 4.6, 0.85, size=16)
line(s, x2 + 2.3, 3.4, x2 + 2.3, 4.0)
note(s, "linear probe", x2 + 2.45, 3.52, 2.0)
box(s, "Belief state", x2, 4.05, 4.6, 0.7, size=16)
note(s, "R² of 0.89 to 0.995 per family, within 0.02 of the paper.", x2, 5.3, 4.6, size=18,
     color=BLACK)

# 8. Controls --------------------------------------------------------------------------------
s = slide("Two controls for the readout",
          "A probe can reach a high R squared without a representation of the belief state, "
          "for two reasons. First, the belief state changes slowly, so neighbouring positions "
          "have nearly equal belief states and activations. The paper trains on a random 20 "
          "percent of the positions, so every test position has a training position within a "
          "few steps. The blocked split trains on one contiguous block and excludes 100 "
          "positions on each side, so the probe is tested only far from its training "
          "positions. Second, two slowly changing series can be related by chance. The null "
          "distribution is the R squared of the same probe after the belief states are shifted "
          "by 500 to 4,500 positions against the activations. The shift preserves the slow "
          "changes and removes the alignment.")
lead(s, "A probe can reach a high R² without a representation of the belief state. Each "
        "control removes one reason.", h=0.5)
half = (W - 2 * LEFT - 0.9) / 2
text(s, "Control 1, the blocked split", LEFT, 2.4, half, 0.4, size=18)
import random as _random
_r = _random.Random(1)
n = 50
picked = set(_r.sample(range(n), 10))
note(s, "Random split of the paper", LEFT, 3.1, half)
cells(s, [TRAIN if i in picked else TEST for i in range(n)], LEFT, 3.45, half, 0.38)
blocked = [TEST] * n
for i in range(20, 30):
    blocked[i] = TRAIN
blocked[19] = blocked[30] = WHITE
note(s, "Blocked split", LEFT, 4.25, half)
cells(s, blocked, LEFT, 4.6, half, 0.38)
swatch(s, TRAIN, "training", LEFT, 5.25)
swatch(s, TEST, "test", LEFT + 1.6, 5.25)
swatch(s, WHITE, "excluded", LEFT + 2.8, 5.25)
note(s, "Neighbouring positions have nearly equal belief states.", LEFT, 5.95, half)
x2 = LEFT + half + 0.9
text(s, "Control 2, the null distribution", x2, 2.4, half, 0.4, size=18)
shades = [TRAIN, MID, TEST]
pattern = [0, 0, 0, 1, 1, 2, 2, 2, 2, 0, 0, 1, 1, 1, 2, 2, 0, 0, 0, 0, 1, 1, 2, 2]
lab = 1.5
note(s, "Data", x2, 3.1, half)
note(s, "activations", x2, 3.5, lab, size=14)
cells(s, [shades[i] for i in pattern], x2 + lab, 3.45, half - lab, 0.3)
note(s, "belief states", x2, 3.85, lab, size=14)
cells(s, [shades[i] for i in pattern], x2 + lab, 3.8, half - lab, 0.3)
note(s, "Null, with the belief states shifted in time", x2, 4.45, half)
note(s, "activations", x2, 4.85, lab, size=14)
cells(s, [shades[i] for i in pattern], x2 + lab, 4.8, half - lab, 0.3)
note(s, "belief states", x2, 5.2, lab, size=14)
shifted = pattern[-7:] + pattern[:-7]
cells(s, [shades[i] for i in shifted], x2 + lab, 5.15, half - lab, 0.3)
note(s, "Two slowly changing series can be related by chance.", x2, 5.95, half)

# 9. Controls, result ------------------------------------------------------------------------
s = slide("Step 2, representation: result of the controls",
          "Each point is one of the 40 HMMs under the random split of the paper (orange) or "
          "the blocked split (blue). The red line is the median of the paper. Under the "
          "blocked split the median R squared changed by less than 0.01 for Mess3, Wing, and "
          "Strata, and decreased from 0.89 to 0.85 for Arch. All null values (grey, lower "
          "panel) were below zero, and the lowest R squared of any HMM under the blocked split "
          "was 0.60. Arch needs the longest memory of the four families, and one direction of "
          "its belief state has no effect on the next letter. Both properties may explain its "
          "lower R squared.")
lead(s, "The readout passed both controls in all four families. The R² decreased under the "
        "blocked split for Arch only.", h=0.5)
image(s, "readout_c.png", 1.5, 2.45, h=4.65)
text(s, [
    "Under the blocked split, R² stayed within 0.01 for three families and went from 0.89 to "
    "0.85 for Arch.",
    "All values of the null distribution were below zero.",
    "The R² reflects the alignment between activations and belief states.",
], 6.3, 2.9, 6.3, 3.5, size=19, gap=18)

# 10. Step 3, method -------------------------------------------------------------------------
s = slide("Step 3, use: method of the edit",
          "A readout shows that the belief state can be computed from the activations. An edit "
          "tests whether the model computes its prediction from this representation. The "
          "target is the belief state of a second sequence B of the same HMM. The embedding is "
          "a least-squares map from belief state to residual stream. A patch replaces the "
          "residual stream of sequence A, at one layer and at the last 10 positions, with the "
          "embedding of the target. A steering edit adds the difference between the embedding "
          "of the target and the embedding of the true belief state. The outcome is the KL "
          "divergence between the prediction of the model and the prediction that belief B "
          "implies. The control is a patch with a random belief state. There are 120 "
          "measurement positions.")
lead(s, "If the model uses the representation, its prediction follows a belief state written "
        "into the activations.", h=0.5)
bw, bh = 3.0, 1.0
xa = [LEFT + 0.3, LEFT + 0.3 + bw + 0.9, LEFT + 0.3 + 2 * (bw + 0.9)]
yb, ya = 2.5, 4.6
box(s, "Sequence B", xa[0], yb, bw, bh, size=17)
box(s, "Belief state of B (target)", xa[1], yb, bw, bh, size=17)
line(s, xa[0] + bw + 0.05, yb + bh / 2, xa[1] - 0.05, yb + bh / 2)
box(s, "Sequence A", xa[0], ya, bw, bh, size=17)
box(s, "Residual stream of A, one layer, last 10 positions", xa[1], ya, bw, bh, size=16)
box(s, "Prediction of the model", xa[2], ya, bw, bh, size=17)
line(s, xa[0] + bw + 0.05, ya + bh / 2, xa[1] - 0.05, ya + bh / 2)
line(s, xa[1] + bw + 0.05, ya + bh / 2, xa[2] - 0.05, ya + bh / 2)
line(s, xa[1] + bw / 2, yb + bh + 0.05, xa[1] + bw / 2, ya - 0.05)
note(s, "written in (patch or steer)", xa[1] + bw / 2 + 0.15, 3.85, 3.2)
dashed_box(s, "Prediction that belief B implies", xa[2], yb, bw, bh, size=16)
line(s, xa[2] + bw / 2, yb + bh + 0.05, xa[2] + bw / 2, ya - 0.05, both=True, dashed=True)
note(s, "compared (KL divergence)", xa[2] + bw / 2 + 0.15, 3.85, 2.6)
note(s, "In the control, a random belief state is written in.", LEFT + 0.3, 6.2, 8.0, size=18)

# 11. Step 3, result -------------------------------------------------------------------------
s = slide("Step 3, use: result of the edit",
          "The vertical axis is the KL divergence between the prediction of the model and the "
          "prediction of the target belief state. Panel b shows it against the edited layer, "
          "with the unedited range in grey. Panel c shows one point per position for edits in "
          "layers 22 to 31, and the shaded column is the random control. The divergence was "
          "0.30 to 0.41 nats without an edit, 0.007 to 0.010 nats after a patch, and 0.015 to "
          "0.027 nats after steering (120 positions). A patch with a random belief state "
          "reduced the divergence to 0.12 to 0.32 nats, so the content of the injected belief "
          "state accounts for most of the effect. My criterion required no decrease under this "
          "control, and that part was not met.")
lead(s, "After a patch in the last third of the layers, Qwen3.5-4B predicted as if it held "
        "the injected belief state.", h=0.5)
image(s, "use_legend.png", LEFT, 2.45, w=7.0)
image(s, "use_bc.png", LEFT, 2.85, h=4.25)
note(s, "KL divergence to the target (nats)", 8.2, 2.75, 4.5)
table(s, [
    ["Without an edit", "0.30 to 0.41"],
    ["Patch", "0.007 to 0.010"],
    ["Steering", "0.015 to 0.027"],
    ["Patch, random belief state", "0.12 to 0.32"],
], 8.2, 3.2, 4.4, [2.6, 1.8], size=16, row_h=0.5)
for cell in s.shapes[-1].table.rows[0].cells:
    cell.text_frame.paragraphs[0].runs[0].font.bold = False
note(s, "The model predicts from the linear representation of the belief state.", 8.2, 5.6,
     4.4, size=18, color=BLACK)

# 12. Direction ------------------------------------------------------------------------------
s = slide("Addition: direction of the edit",
          "The probe maps activations to belief states, and the embedding maps belief states "
          "to activations. The two maps give different directions in the residual stream. I "
          "applied edits of equal norm along the embedding (steering), along the probe "
          "direction, and along a random direction. The horizontal axis of the figure is the "
          "distance of the probe readout from the target after the edit, and the vertical axis "
          "is the distance of the prediction from the target. The edit along the probe "
          "direction (green) moved the readout past the target, and the prediction stayed at "
          "the unedited level. The random direction changed neither. At this norm, a change of "
          "a probe readout did not indicate a change of the prediction.")
lead(s, "An edit along the probe direction changed the probe readout and left the prediction "
        "unchanged.", h=0.5)
bw, bh = 2.3, 0.9
x1, x3, yq = LEFT, LEFT + 3.6, 3.0
box(s, "Residual stream", x1, yq, bw, bh, size=16)
box(s, "Belief state", x3, yq, bw, bh, size=16)
line(s, x1 + bw + 0.05, yq + 0.28, x3 - 0.05, yq + 0.28)
note(s, "probe (read)", x1 + bw, yq - 0.12, x3 - x1 - bw, size=13, align=PP_ALIGN.CENTER)
line(s, x3 - 0.05, yq + 0.65, x1 + bw + 0.05, yq + 0.65)
note(s, "embedding (write)", x1 + bw, yq + 0.72, x3 - x1 - bw, size=13, align=PP_ALIGN.CENTER)
text(s, [
    "An edit along the embedding moved the readout and the prediction to the target.",
    "An edit along the probe direction moved the readout, and the prediction stayed.",
    "A direction for steering or monitoring has to be validated on behaviour.",
], LEFT, 4.4, 5.9, 2.6, size=18, gap=14)
image(s, "use_legend.png", 6.9, 2.45, w=5.7)
image(s, "use_d.png", 7.6, 2.85, h=4.25)

# 13. Conclusions ----------------------------------------------------------------------------
s = slide("Conclusions",
          "The three results of Balcells et al. held on Qwen3.5-4B with independent code and "
          "new sequences. In this controlled setting, a pretrained language model inferred the "
          "hidden state of a process from its prompt and predicted from that estimate. The "
          "estimate could be read and overwritten with linear maps, which monitoring of the "
          "beliefs of a model requires. The evidence covers one model, synthetic letter "
          "sequences, and edits on one parameter setting per family with 30 positions each. "
          "The next steps are an edit along the probe direction scaled to end at the target, "
          "the edits on all 40 HMMs, and a second model.")
bw, bh, by = 3.7, 1.2, 1.7
results = [
    ("Step 1: behaviour", "Held on 40 of 40 HMMs."),
    ("Step 2: representation", "Held. R² within 0.02 of the paper, and both controls passed."),
    ("Step 3: use", "Held. The prediction followed the injected belief state."),
]
xs = chain(s, [a for a, _ in results], by, bw, 0.75, gap=0.42, size=17)
for x, (_, r) in zip(xs, results):
    note(s, r, x, by + 0.9, bw, 0.9, size=17, color=BLACK)
text(s, [
    "Qwen3.5-4B inferred the hidden state of a process from its prompt and predicted from "
    "that estimate.",
    "The estimate could be read and overwritten with linear maps. An edit along the probe "
    "direction left the prediction unchanged.",
    "The evidence covers one model, synthetic sequences, and edits on one HMM per family.",
], LEFT, 3.9, W - 2 * LEFT, 3.0, size=20, bullets=True, gap=14)

out = HERE / "belief_states_slides.pptx"
prs.save(out)
print(out, number, "slides")
