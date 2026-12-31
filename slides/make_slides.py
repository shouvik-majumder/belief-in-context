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


# 1. Title -----------------------------------------------------------------------------------
s = prs.slides.add_slide(prs.slide_layouts[6])
number += 1
text(s, "Belief states in the residual stream of Qwen3.5-4B", LEFT, 2.3, W - 2 * LEFT, 1.2, size=36)
s.shapes[-1].text_frame.paragraphs[0].runs[0].font.bold = True
text(s, ["A reproduction of Balcells et al. (2026), Large Language Models Develop Belief State "
         "Geometry In-Context, arXiv:2609.17376"], LEFT, 3.75, W - 2 * LEFT, 1.0, size=20)
text(s, ["Shouvik Majumder", "GEAR final project, January 2027"], LEFT, 5.3, W - 2 * LEFT, 1.0,
     size=18, color=GREY, gap=4)
s.notes_slide.notes_text_frame.text = (
    "We reproduced three results of this paper on one open model, and we added a few checks.")

# 2. Question --------------------------------------------------------------------------------
s = slide("Question: does a language model keep track of things that it infers from context?",
          "The motivation is monitoring. If a model holds an estimate of something that is never "
          "written in the text, we would like to read that estimate and test whether the model "
          "uses it. The paper studies this in a setting where the correct estimate is known.")
text(s, [
    "A text has a source, and the source has properties that are never written in the text.",
    "Balcells et al. (2026) gave language models sequences of letters from a simple random "
    "process, for which the correct inference about the source is known exactly.",
    "They made three claims, and we tested each one on Qwen3.5-4B, a pretrained model with 4 "
    "billion parameters.",
], LEFT, 1.75, W - 2 * LEFT, 2.6, size=20, gap=14)
table(s, [
    ["Claim", "Statement"],
    ["1", "The model predicts the next letter from the context."],
    ["2", "The model's estimate of the hidden state can be read from its activations with a "
          "linear map."],
    ["3", "Changing this estimate in the activations changes the prediction."],
], LEFT, 4.55, W - 2 * LEFT, [1.2, W - 2 * LEFT - 1.2], size=17, row_h=0.5)

# 3. HMM and belief state --------------------------------------------------------------------
s = slide("A hidden Markov model and its belief state",
          "Left to right: how the process moves between three hidden states, which letters each "
          "state emits, 60 letters with the true state as a coloured bar and the belief below "
          "it, and all beliefs drawn in a triangle. A corner means certainty about one state.")
image(s, "mess3.png", LEFT, 1.45, w=W - 2 * LEFT)
text(s, [
    "A hidden Markov model (HMM) moves between a few hidden states and emits one letter per "
    "step. A reader sees the letters and never the states.",
    "The belief state is the probability of each hidden state given the letters so far. It "
    "follows exactly from Bayes' rule, and it gives the best possible prediction of the next "
    "letter.",
    "With three states, each belief is a point in a triangle, and the beliefs of one HMM form "
    "a shape that is specific to that HMM.",
], LEFT, 4.5, W - 2 * LEFT, 2.5, size=18, bullets=True)

# 4. Setup -----------------------------------------------------------------------------------
s = slide("Setup",
          "Everything is measured late in the sequence, after the model has seen at least "
          "15,000 letters. The residual stream is the vector that each layer reads from and "
          "writes to.")
text(s, "Input to the model", LEFT, 1.6, 5, 0.4, size=16, color=GREY)
box(s, "F Q V F Q Q F V V Q F Q ...   (20,000 letters, one token each)", LEFT, 2.0, 7.6, 0.7,
    size=18)
text(s, [
    "No instruction and no fine-tuning. The model only reads the letters.",
    "4 families of HMMs (Mess3, Arch, Wing, and Strata) with 10 parameter settings each, which "
    "gives 40 HMMs. 10 sequences per HMM.",
    "All measurements use the last 5,000 positions of each sequence.",
    "At each position we recorded the model's probabilities for the next letter and the "
    "residual stream at each of the 32 layers. The residual stream is the vector of 2,560 "
    "numbers per position that every layer reads from and writes to.",
    "The code was written from the paper. The criterion for each claim was fixed before the "
    "runs.",
], LEFT, 3.1, W - 2 * LEFT, 3.8, size=18, bullets=True)

# 5. Claim 1 ---------------------------------------------------------------------------------
s = slide("Claim 1: the model predicts the next letter from the context",
          "Each grey line is one HMM: the error of an ideal observer that remembers k letters. "
          "Each blue point places the model on the line of its HMM. The model sits at about "
          "four letters of memory.")
image(s, "use_a.png", LEFT, 1.6, h=5.2)
text(s, [
    "Error: the KL divergence between the model's prediction and the true next-letter "
    "probabilities (in nats, zero when they are equal).",
    "Reference: an ideal observer that knows the HMM and remembers only the last k letters.",
    "The model was more accurate than the observer of one letter for 40 of 40 HMMs.",
    "The model was as accurate as an observer of 3.5 to 4.2 letters (median per family, range "
    "1.9 to 9.0).",
    "Criterion met.",
], 4.8, 1.8, W - 4.8 - LEFT, 4.8, size=18, bullets=True)

# 6. Claim 2, picture ------------------------------------------------------------------------
s = slide("Claim 2: the belief can be read from the residual stream with a linear map",
          "Top row: the true beliefs of 2,500 positions. Bottom row: the beliefs that the probe "
          "decodes for the same positions, which were not in its training set. The corners and "
          "edges are recovered and the fine structure is blurred.")
image(s, "readout_ab.png", LEFT, 1.55, h=5.35)
text(s, [
    "A linear probe is a least-squares linear map from the activations of one layer to the "
    "belief.",
    "The probe is fit on one part of the positions and tested on the others.",
    "Top: true beliefs. Bottom: beliefs decoded by the probe on test positions.",
    "The decoded beliefs show the corners and edges of the true shapes.",
], 8.4, 1.8, W - 8.4 - LEFT, 4.8, size=18, bullets=True)

# 7. Claim 2, numbers ------------------------------------------------------------------------
s = slide("The readout agrees with the paper, and it holds under a stricter test",
          "R squared is the fraction of the variance of the belief that the probe explains. "
          "The blocked split removes neighbouring positions from the training set. The null "
          "shifts the beliefs in time against the activations, and all null values are below "
          "zero.")
table(s, [
    ["Family", "R², paper", "R², reproduction", "R², blocked split"],
    ["Mess3", "0.987", "0.984", "0.979"],
    ["Arch", "0.908", "0.889", "0.845"],
    ["Wing", "0.993", "0.993", "0.986"],
    ["Strata", "0.995", "0.995", "0.988"],
], LEFT, 1.7, 7.0, [1.3, 1.5, 2.1, 2.1], size=16)
text(s, [
    "R² is the fraction of the variance of the belief that the probe explains. Values are "
    "medians over the 10 settings of a family, with 10 sequences per setting.",
    "Neighbouring positions have almost the same belief. The blocked split trains on one "
    "contiguous block and tests away from it.",
    "Null: the same probe after the beliefs are shifted in time against the activations. All "
    "null values were below zero.",
    "Criterion met (within 0.03 of the paper).",
], LEFT, 4.25, 7.0, 2.8, size=16, bullets=True, gap=8)
image(s, "readout_c.png", 8.2, 1.5, h=5.5)

# 8. Claim 3, method -------------------------------------------------------------------------
s = slide("Claim 3: does the model use this representation?",
          "A good readout does not show that the model uses what the probe reads. The test is to "
          "write another belief into the activations and to check whether the prediction "
          "follows the new belief.")
text(s, "A readout shows that the belief can be computed from the activations. To test whether "
        "the model uses it, we wrote the belief of another sequence into the residual stream.",
     LEFT, 1.6, W - 2 * LEFT, 0.9, size=18)
bw, bh, by = 2.6, 1.15, 2.85
xs = [LEFT + i * (bw + 0.51) for i in range(4)]
for x, label in zip(xs, [
    "Belief of another sequence (the target)",
    "Embedding: least-squares map from belief to activations",
    "Residual stream of one layer, last 10 positions",
    "Prediction of the next letter",
]):
    box(s, label, x, by, bw, bh)
for x in xs[:-1]:
    arrow(s, x + bw + 0.06, by + bh / 2, x + bw + 0.45)
text(s, [
    "Patch: the activations are replaced by the embedding of the target belief.",
    "Steer: the activations are shifted by the difference between the embedding of the target "
    "belief and the embedding of the true belief.",
    "Score: the KL divergence between the model's prediction and the prediction that the "
    "target belief implies. A low value means that the prediction followed the edit.",
    "120 measurement positions: 3 per sequence, 10 sequences, 4 families.",
], LEFT, 4.4, W - 2 * LEFT, 2.6, size=18, bullets=True)

# 9. Claim 3, result -------------------------------------------------------------------------
s = slide("Edits move the prediction to the injected belief",
          "Left: distance to the target prediction against the layer that was edited. Edits in "
          "the last third of the layers work best. Right: one point per position. The shaded "
          "column is the control with a random belief.")
image(s, "use_legend.png", LEFT, 1.5, w=7.2)
image(s, "use_bc.png", LEFT, 1.95, h=5.1)
text(s, [
    "Without an edit, the prediction was 0.30 to 0.41 nats from the target.",
    "After a patch in the last third of the layers: 0.007 to 0.010 nats.",
    "After steering: 0.015 to 0.027 nats.",
    "Control, a patch with a random belief: 0.12 to 0.32 nats. The specific belief accounts "
    "for most of the effect.",
    "Criterion met for the injected belief. The criterion asked for no drop under the control, "
    "and the control showed a smaller drop.",
], 8.3, 1.9, W - 8.3 - LEFT, 5.0, size=17, bullets=True)

# 10. Direction ------------------------------------------------------------------------------
s = slide("Added test: the direction of the edit",
          "Horizontal axis: how far the probe readout is from the target after the edit. "
          "Vertical axis: how far the prediction is from the target. The green points are edits "
          "along the probe direction. Their readout moved far, and their prediction stayed with "
          "the unedited points.")
image(s, "use_legend.png", LEFT, 1.5, w=6.6)
image(s, "use_d.png", LEFT + 0.6, 1.95, h=5.1)
text(s, [
    "The probe defines a second direction: the smallest change of the activations that moves "
    "the probe readout to the target.",
    "We applied this edit, and an edit along a random direction, at the same size as the "
    "steering edit.",
    "Probe direction: the readout moved past the target, and the prediction stayed at its "
    "unedited value.",
    "Random direction: neither moved.",
    "At this edit size, the model predicts from the directions along which the activations "
    "vary with the belief. The direction that the probe reads had no effect.",
], 7.6, 1.8, W - 7.6 - LEFT, 5.2, size=17, bullets=True)

# 11. Summary --------------------------------------------------------------------------------
s = slide("Summary", "All three claims held on this model, with one qualification for the "
                     "control of claim 3.")
table(s, [
    ["Claim", "Paper", "Reproduction on Qwen3.5-4B"],
    ["1. Prediction from context", "Better than an observer of one letter",
     "Met for 40 of 40 HMMs. Equal to an observer of 3.5 to 4.2 letters."],
    ["2. Linear readout of the belief", "R² of 0.987, 0.908, 0.993, and 0.995",
     "Met. R² of 0.984, 0.889, 0.993, and 0.995. All null values below zero."],
    ["3. Edits change the prediction", "Shown in a figure, no numbers",
     "Met. 0.007 to 0.010 nats after a patch, against 0.30 to 0.41 unedited (120 positions). "
     "A random belief gave a smaller drop."],
    ["Added: direction of the edit", "Not tested",
     "An edit along the probe direction moved the readout and left the prediction unchanged."],
], LEFT, 1.7, W - 2 * LEFT, [3.2, 3.4, W - 2 * LEFT - 6.6], size=16, row_h=0.85)

# 12. Limits ---------------------------------------------------------------------------------
s = slide("Limits and next steps",
          "The first Arch result is a useful lesson: we compared one setting with a median of "
          "ten, and the difference went away after all ten were run.")
text(s, "Limits", LEFT, 1.6, 5, 0.4, size=16, color=GREY)
text(s, [
    "One model. The paper tested six.",
    "The edits cover one parameter setting per family, with 30 positions each.",
    "The probe has more inputs (2,560) than training positions (1,000), so it fits the training "
    "set exactly, and its null values lie far below zero.",
    "Our first Arch result was 0.816 against 0.908. We had compared one setting with the paper's "
    "median over ten. The median over all ten settings was 0.889.",
], LEFT, 2.05, W - 2 * LEFT, 2.7, size=18, bullets=True, gap=8)
text(s, "Next steps", LEFT, 4.85, 5, 0.4, size=16, color=GREY)
text(s, [
    "An edit along the probe direction scaled to place the readout exactly on the target.",
    "The edits on all 40 HMMs, and a second model.",
], LEFT, 5.3, W - 2 * LEFT, 1.4, size=18, bullets=True, gap=8)

# 13. Additional reproductions ---------------------------------------------------------------
s = slide("Additional reproductions (partial)",
          "Two further reproductions were started on the same GPU. Both are partial, and neither "
          "is part of the submitted project.")
table(s, [
    ["Paper", "Models", "Status"],
    ["Gurnee et al. (2026), When Models Manipulate Manifolds: how a model counts characters to "
     "place a line break",
     "Qwen2.5-1.5B and Qwen3-1.7B-Base, 1 data seed each",
     "Partly reproduced. The count representation met 3 of 4 and 2 of 4 criteria, the "
     "interventions met 1 of 4, and one attention head met both criteria on Qwen3."],
    ["Levinson (2026), Finding Belief Geometries with Sparse Autoencoders",
     "Gemma-2-9B",
     "Not reproduced so far. 0 of 15 fits of the three published feature clusters passed the "
     "test for simplex geometry, and the steering test failed on 1 fit. One claim is "
     "unfinished."],
], LEFT, 1.8, W - 2 * LEFT, [4.2, 2.9, W - 2 * LEFT - 7.1], size=15, row_h=1.3)

out = HERE / "belief_states_slides.pptx"
prs.save(out)
print(out, number, "slides")
