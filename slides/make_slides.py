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
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    style(tf.paragraphs[0].runs[0], size)
    return b


def arrow(s, x1, y, x2):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y), Inches(x2), Inches(y))
    c.line.color.rgb = GREY
    c.line.width = Pt(1.25)
    ln = c.line._get_or_add_ln()
    tail = ln.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd",
                          {"type": "triangle"})
    ln.append(tail)


def lead(s, sentence, y=1.5, h=0.9):
    """The finding or purpose of the slide, in one or two sentences below the title."""
    return text(s, sentence, LEFT, y, W - 2 * LEFT, h, size=20)


TRAIN = RGBColor(0x33, 0x33, 0x33)
TEST = RGBColor(0xD0, 0xD0, 0xD0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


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
          "Purpose of the slide: the open problem. The behaviour of in-context learning is "
          "known, and the representation behind it is the open part. The Bayesian account "
          "makes a statement about what the model should represent, and that statement can be "
          "tested only where the correct inference is known.")
text(s, [
    "A pretrained language model can learn a pattern from its prompt, with no change of its "
    "weights. This ability is called in-context learning.",
    "The behaviour of in-context learning is well characterized. The representations inside "
    "the model that produce this behaviour are poorly understood.",
    "One theory describes in-context learning as Bayesian inference: the model infers the "
    "process that generated the prompt, and predicts from this inference (Xie et al. 2022).",
    "A test of this theory inside the model needs a process for which the correct inference "
    "is known exactly at every position of the prompt.",
], LEFT, 1.6, W - 2 * LEFT, 3.3, size=19, bullets=True, gap=12)
bw, bh, by = 2.6, 0.95, 5.25
xs = [LEFT + i * (bw + 0.51) for i in range(4)]
for x, label in zip(xs, ["Hidden process", "Prompt generated by the process",
                         "Language model", "Prediction of the next token"]):
    box(s, label, x, by, bw, bh)
for x in xs[:-1]:
    arrow(s, x + bw + 0.06, by + bh / 2, x + bw + 0.45)
text(s, "inferred state of the hidden process", xs[2], by + bh + 0.08, bw, 0.5, size=13,
     color=GREY, align=PP_ALIGN.CENTER)

# 3. HMM and belief state --------------------------------------------------------------------
s = slide("Hidden Markov models and belief states",
          "Purpose: define the object that the whole talk is about. The figure shows one HMM "
          "of the Mess3 family. From left to right: transition probabilities between the three "
          "hidden states, probability of each letter in each state, 60 letters with the true "
          "state as a coloured bar and the belief state below, and the belief states of 5,000 "
          "positions in the triangle.")
image(s, "mess3.png", LEFT, 1.45, w=W - 2 * LEFT)
text(s, [
    "A hidden Markov model (HMM) moves between a small number of hidden states and emits one "
    "letter at each step. Only the letters are observed.",
    "The belief state at a position is the probability of each hidden state given the letters "
    "up to that position. It follows from Bayes' rule, so the correct inference is known "
    "exactly, and it gives the optimal prediction of the next letter.",
    "A belief state over three hidden states is a point in a triangle, and each corner is "
    "certainty about one state. The belief states of one HMM form a set with a shape that "
    "depends on the HMM.",
], LEFT, 4.5, W - 2 * LEFT, 2.5, size=18, bullets=True)

# 4. Claims and significance -----------------------------------------------------------------
s = slide("Prediction of the theory and claims of Balcells et al.",
          "Purpose: why the paper matters. The first block is the scientific claim. The "
          "statement about in-context learning is the conclusion of the authors. The statement "
          "about alignment is my own reason for choosing the paper.")
text(s, [
    "Computational mechanics predicts that a system that predicts an HMM optimally represents "
    "the belief state. Shai et al. (2024) found the belief state linearly encoded in the "
    "residual stream of small transformers trained on HMM data.",
    "Balcells et al. (2026) tested this prediction on six pretrained language models with 2 to "
    "9 billion parameters, with no fine-tuning. Three of the four HMM families were designed "
    "for the study.",
    "They reported that the belief state is linearly decodable from the activations (R² of "
    "0.83 to 0.99), and that edits of this representation change the predictions.",
], LEFT, 1.6, W - 2 * LEFT, 2.9, size=18, bullets=True, gap=10)
text(s, "Significance", LEFT, 4.5, 5, 0.4, size=16, color=GREY)
text(s, [
    "The authors conclude that the result is evidence, at the level of representations, that "
    "in-context learning approximates Bayesian prediction over a process that the model "
    "infers from the context.",
    "My reason for choosing the paper is its relevance to alignment. The model holds an "
    "estimate of a variable that appears neither in its input nor in its output. Monitoring "
    "what a model believes requires methods that read such an estimate and test whether the "
    "model uses it.",
], LEFT, 4.95, W - 2 * LEFT, 2.1, size=18, bullets=True, gap=10)

# 5. Aim and design --------------------------------------------------------------------------
s = slide("Aim and design of the reproduction",
          "Purpose: the logic of the three steps. Each step answers an objection to the step "
          "before it. Setup: the model reads only the letters. All measurements are late in "
          "the sequence, after at least 15,000 letters of context.")
lead(s, "I tested whether the three results hold on Qwen3.5-4B with independent code, new "
        "sequences, and stricter controls for the probe.", h=0.8)
bw, bh, by = 3.7, 1.25, 2.55
xs = [LEFT + i * (bw + 0.42) for i in range(3)]
steps = [
    ("Step 1, behaviour: the model predicts the next letter from the context.",
     "Without accurate prediction there is no inference to explain."),
    ("Step 2, representation: the belief state is linearly decodable from the activations.",
     "A rule on the last few letters can also predict accurately. The activations show what "
     "the model computes."),
    ("Step 3, use: an edit of the belief state in the activations changes the prediction.",
     "A probe shows that the belief state can be read. An edit tests whether the model uses "
     "it."),
]
for x, (label, reason) in zip(xs, steps):
    box(s, label, x, by, bw, bh, size=16)
    text(s, reason, x, by + bh + 0.12, bw, 1.0, size=15, color=GREY)
for x in xs[:-1]:
    arrow(s, x + bw + 0.05, by + bh / 2, x + bw + 0.37)
text(s, [
    "The input is 20,000 letters sampled from one HMM (\" F Q V F Q ...\", one token per "
    "letter), with no instruction and no fine-tuning.",
    "The paper defines 40 HMMs in four families (Mess3, Arch, Wing, and Strata). I sampled 10 "
    "sequences per HMM and measured on the last 5,000 positions of each sequence.",
    "I fixed the criterion for each claim before the runs.",
], LEFT, 5.2, W - 2 * LEFT, 1.9, size=16, bullets=True, gap=6)

# 6. Step 1 ----------------------------------------------------------------------------------
s = slide("Step 1, behaviour: prediction of the next letter",
          "Purpose: show that there is in-context inference to explain. The model beats the "
          "observer of one letter everywhere, and sits at about four letters of memory.")
lead(s, "Qwen3.5-4B predicted the next letter more accurately than an observer of one letter "
        "on all 40 HMMs, and as accurately as an ideal observer that remembers about 4 "
        "letters.")
image(s, "use_a.png", LEFT, 2.5, h=4.5)
text(s, [
    "The error of a prediction is its KL divergence from the true next-letter probabilities. "
    "The error of a perfect prediction is 0.",
    "Each grey line is one HMM and shows the error of an ideal observer that knows the HMM and "
    "remembers only the last k letters.",
    "Each blue point is the model on one HMM, placed at the k with the same error (median 3.5 "
    "to 4.2 letters per family).",
    "The model therefore learned each process from the prompt. Equal accuracy can come from "
    "different computations, so step 2 examines the activations.",
], 4.4, 2.65, W - 4.4 - LEFT, 4.3, size=17, bullets=True)

# 7. Step 2, picture -------------------------------------------------------------------------
s = slide("Step 2, representation: readout of the belief state",
          "Purpose: the central result. One sequence per family, 2,500 positions that were not "
          "in the training set of the probe. The colour of a point is its true belief state, "
          "so the same position has the same colour in both rows.")
lead(s, "A linear map from the residual stream of Qwen3.5-4B recovered the belief states of "
        "all four HMM families.", h=0.5)
image(s, "readout_ab.png", LEFT, 2.5, h=4.55)
text(s, [
    "The residual stream is the vector of 2,560 numbers per position that each layer of the "
    "model reads and updates.",
    "A linear probe is a least-squares linear map from this vector to the belief state. It is "
    "fit on one part of the positions and evaluated on the rest.",
    "The top row shows the true belief states, and the bottom row shows the belief states "
    "decoded by the probe.",
    "The model never received the hidden states. Its activations contain the probability of "
    "each hidden state, with the corners and edges of the true sets.",
    "The median R² per family was 0.89 to 0.995, within 0.02 of the paper.",
], 7.3, 2.55, W - 7.3 - LEFT, 4.5, size=16, bullets=True, gap=7)

# 8. Controls --------------------------------------------------------------------------------
s = slide("Two controls for the readout",
          "Purpose: explain why a high R squared alone is weak evidence here, and what each "
          "control removes. Both controls are additions to the paper. Each cell in the "
          "diagram stands for a group of positions along one sequence.")
lead(s, "A probe can reach a high R² without a representation of the belief state, for two "
        "reasons. Each control removes one of them.", h=0.5)
text(s, "Reason 1: neighbouring positions", LEFT, 2.5, 6, 0.4, size=16, color=GREY)
text(s, "The belief state changes slowly, so neighbouring positions have nearly equal belief "
        "states and nearly equal activations. The paper trains the probe on a random 20 "
        "percent of the positions, so each test position has a training position within a "
        "few steps.", LEFT, 2.9, 6.0, 1.3, size=15)
import random as _random
n = 50
_r = _random.Random(1)
picked = set(_r.sample(range(n), 10))
rand = [TRAIN if i in picked else TEST for i in range(n)]
text(s, "Random split of the paper", LEFT, 4.25, 6, 0.3, size=14)
cells(s, rand, LEFT, 4.57, 6.0, 0.3)
blocked = [TEST] * n
for i in range(20, 30):
    blocked[i] = TRAIN
blocked[19] = blocked[30] = WHITE
text(s, "Blocked split", LEFT, 5.02, 6.2, 0.3, size=14)
cells(s, blocked, LEFT, 5.34, 6.0, 0.3)
swatch(s, TRAIN, "training positions", LEFT, 5.78)
swatch(s, TEST, "test positions", LEFT + 2.3, 5.78)
swatch(s, WHITE, "excluded", LEFT + 4.2, 5.78)
text(s, "The blocked split trains on one contiguous block and excludes 100 positions on each "
        "side, so the probe is tested only on positions far from its training positions (5 "
        "blocks in turn, mean R²).", LEFT, 6.2, 6.0, 0.9, size=15)
x2 = 7.3
text(s, "Reason 2: slow changes of both series", x2, 2.5, 5.3, 0.4, size=16, color=GREY)
text(s, [
    "The belief states and the activations both change slowly along a sequence. Two slowly "
    "changing series can be related by chance.",
    "The null distribution is the R² of the same probe after the belief states are shifted by "
    "500 to 4,500 positions against the activations (200 shifts per HMM).",
    "The shift preserves the slow changes of both series and removes the alignment between "
    "them. A representation of the belief state predicts a high R² for the aligned data and a "
    "low R² for every shift.",
], x2, 2.9, W - x2 - LEFT, 4.2, size=15, gap=10)

# 9. Controls, result ------------------------------------------------------------------------
s = slide("Step 2, representation: result of the controls",
          "Purpose: the readout survives both controls. Each point is one HMM. The lower panel "
          "continues the same axis below zero for the null values.")
lead(s, "The readout passed both controls in all four families. The R² decreased under the "
        "blocked split for the Arch family only.", h=0.5)
image(s, "readout_c.png", 8.6, 2.35, h=4.7)
text(s, [
    "Each point is one of the 40 HMMs under the random split of the paper (orange) or the "
    "blocked split (blue). The red line is the median of the paper.",
    "Under the blocked split the median R² changed by less than 0.01 for Mess3, Wing, and "
    "Strata, and decreased from 0.89 to 0.85 for Arch.",
    "All null values (grey) were below zero. The lowest R² of any HMM under the blocked split "
    "was 0.60.",
    "Arch needs the longest memory of the four families, and one direction of its belief state "
    "has no effect on the next letter. Both properties may explain its lower R².",
    "The R² therefore reflects the alignment between the activations and the belief states.",
], LEFT, 2.55, 7.4, 4.5, size=17, bullets=True, gap=8)

# 10. Step 3, method -------------------------------------------------------------------------
s = slide("Step 3, use: method of the edit",
          "Purpose: explain the causal test. The target belief state comes from a second "
          "sequence of the same HMM. The edit is applied at one layer and at the last 10 "
          "positions before the measurement.")
lead(s, "A readout shows that the belief state can be computed from the activations. An edit "
        "tests whether the model computes its prediction from this representation.")
bw, bh, by = 2.6, 1.15, 2.75
xs = [LEFT + i * (bw + 0.51) for i in range(4)]
for x, label in zip(xs, [
    "Belief state of a second sequence (target)",
    "Embedding: least-squares map from belief state to residual stream",
    "Residual stream at one layer, last 10 positions",
    "Prediction of the next letter",
]):
    box(s, label, x, by, bw, bh)
for x in xs[:-1]:
    arrow(s, x + bw + 0.06, by + bh / 2, x + bw + 0.45)
text(s, [
    "A patch replaces the residual stream with the embedding of the target belief state.",
    "A steering edit adds the difference between the embedding of the target belief state and "
    "the embedding of the true belief state.",
    "The outcome is the KL divergence between the prediction of the model and the prediction "
    "that the target belief state implies. If the model uses the representation, this "
    "divergence is close to 0 after the edit.",
    "The control is a patch with a random belief state. There are 120 measurement positions "
    "(3 per sequence, 10 sequences per family, and 4 families).",
], LEFT, 4.25, W - 2 * LEFT, 2.8, size=17, bullets=True)

# 11. Step 3, result -------------------------------------------------------------------------
s = slide("Step 3, use: result of the edit",
          "Purpose: the model uses the representation. Panel b shows the divergence against the "
          "edited layer, with the unedited range in grey. Panel c shows one point per position "
          "for edits in layers 22 to 31. The shaded column is the random control.")
lead(s, "After a patch in the last third of the layers, Qwen3.5-4B predicted as if it held "
        "the injected belief state.", h=0.5)
image(s, "use_legend.png", LEFT, 2.45, w=6.6)
image(s, "use_bc.png", LEFT, 2.85, h=4.2)
text(s, [
    "The vertical axis is the divergence between the prediction of the model and the "
    "prediction of the target belief state.",
    "The divergence was 0.30 to 0.41 nats without an edit, 0.007 to 0.010 nats after a patch, "
    "and 0.015 to 0.027 nats after steering.",
    "A patch with a random belief state reduced the divergence to 0.12 to 0.32 nats, so the "
    "content of the injected belief state accounts for most of the effect. My criterion "
    "required no decrease under this control, and that part was not met.",
    "The model therefore predicts from the linear representation of the belief state.",
], 7.4, 2.55, W - 7.4 - LEFT, 4.5, size=16, bullets=True, gap=7)

# 12. Direction ------------------------------------------------------------------------------
s = slide("Addition: direction of the edit",
          "Purpose: the result that goes beyond the paper. The horizontal axis is the distance "
          "of the probe readout from the target belief state after the edit. Two belief states "
          "are at most 2 apart, so points right of the dotted line have a readout outside the "
          "triangle. The green points are the edits along the probe direction.")
lead(s, "An edit along the probe direction changed the probe readout and left the prediction "
        "unchanged.", h=0.5)
image(s, "use_legend.png", LEFT, 2.45, w=6.2)
image(s, "use_d.png", LEFT + 0.6, 2.85, h=4.2)
text(s, [
    "The probe maps activations to belief states, and the embedding maps belief states to "
    "activations. The two maps give different directions in the residual stream.",
    "I applied edits of equal norm along the embedding (steering), along the probe direction, "
    "and along a random direction.",
    "The edit along the probe direction (green) moved the readout past the target, and the "
    "prediction stayed at the unedited level. The random direction changed neither.",
    "A probe therefore shows where the belief state can be read, and the model predicts from "
    "the directions of the embedding. At this norm, a change of a probe readout did not "
    "indicate a change of the prediction.",
], 7.3, 2.55, W - 7.3 - LEFT, 4.5, size=16, bullets=True, gap=7)

# 13. Conclusions ----------------------------------------------------------------------------
s = slide("Conclusions",
          "Purpose: what held, what it implies, and how far the evidence goes.")
cw = (W - 2 * LEFT - 0.6) / 2
text(s, "Findings", LEFT, 1.6, cw, 0.4, size=16, color=GREY)
text(s, [
    "The three results of Balcells et al. held on Qwen3.5-4B with independent code and new "
    "sequences.",
    "The linear readout of the belief state held under the blocked split and against the null "
    "distribution, with a lower R² for Arch.",
    "The prediction of the model followed a belief state injected into the residual stream.",
    "An edit along the probe direction changed the readout and left the prediction unchanged.",
], LEFT, 2.05, cw, 3.2, size=17, bullets=True)
x2 = LEFT + cw + 0.6
text(s, "Implication", x2, 1.6, cw, 0.4, size=16, color=GREY)
text(s, [
    "In this controlled setting, a pretrained language model inferred the hidden state of a "
    "process from its prompt and predicted from that estimate.",
    "The estimate could be read and overwritten with linear maps, which monitoring of the "
    "beliefs of a model requires. The direction used for an edit has to be validated by its "
    "effect on behaviour.",
], x2, 2.05, cw, 3.2, size=17, bullets=True)
text(s, "Limits and next steps", LEFT, 5.45, 6, 0.4, size=16, color=GREY)
text(s, [
    "The evidence covers one model, synthetic letter sequences, and edits on one parameter "
    "setting per family with 30 positions each.",
    "The next steps are an edit along the probe direction scaled to end at the target, the "
    "edits on all 40 HMMs, and a second model.",
], LEFT, 5.88, W - 2 * LEFT, 1.2, size=17, bullets=True, gap=6)

out = HERE / "belief_states_slides.pptx"
prs.save(out)
print(out, number, "slides")
