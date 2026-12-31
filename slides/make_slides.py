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
text(s, "Reproduction of belief state geometry in context on Qwen3.5-4B", LEFT, 2.3,
     W - 2 * LEFT, 1.2, size=34)
s.shapes[-1].text_frame.paragraphs[0].runs[0].font.bold = True
text(s, ["Balcells et al. (2026), Large Language Models Develop Belief State Geometry "
         "In-Context, arXiv:2609.17376"], LEFT, 3.75, W - 2 * LEFT, 1.0, size=20)
text(s, ["Shouvik Majumder", "GEAR final project, January 2027"], LEFT, 5.3, W - 2 * LEFT, 1.0,
     size=18, color=GREY, gap=4)

# 2. Paper and aim ---------------------------------------------------------------------------
s = slide("Paper and aim of the reproduction",
          "Balcells et al. tested six models between 2 and 9 billion parameters. Qwen3.5-4B is "
          "one of them. The belief state and the residual stream are defined on the next two "
          "slides.")
text(s, [
    "Balcells et al. (2026) gave pretrained language models long sequences of letters "
    "generated by a hidden Markov model (HMM).",
    "They showed that the activations of the model track the belief state of the HMM, the "
    "probability of each hidden state given the letters seen so far, and that editing this "
    "representation changes the predictions of the model.",
    "I tested the three claims below on Qwen3.5-4B, one of the six models of the paper.",
], LEFT, 1.7, W - 2 * LEFT, 2.7, size=20, bullets=True, gap=12)
table(s, [
    ["Claim", "Statement"],
    ["1", "The model predicts the next letter of the sequence from the context."],
    ["2", "The belief state is linearly decodable from the activations."],
    ["3", "Writing another belief state into the activations changes the prediction of the "
          "model."],
], LEFT, 4.65, W - 2 * LEFT, [1.2, W - 2 * LEFT - 1.2], size=17, row_h=0.5)

# 3. HMM and belief state --------------------------------------------------------------------
s = slide("Hidden Markov models and belief states",
          "The figure shows one of the 40 HMMs, from the Mess3 family. From left to right: the "
          "transition probabilities between the three hidden states, the probability of each "
          "letter in each state, 60 letters with the true state as a coloured bar and the "
          "belief state below, and the belief states of 5,000 positions in the triangle.")
image(s, "mess3.png", LEFT, 1.45, w=W - 2 * LEFT)
text(s, [
    "An HMM moves between a small number of hidden states and emits one letter at each step. "
    "Only the letters are observed.",
    "The belief state at a position is the probability of each hidden state given the letters "
    "up to that position. The belief state follows from Bayes' rule and gives the optimal "
    "prediction of the next letter.",
    "A belief state over three hidden states is a point in a triangle. Each corner is "
    "certainty about one state. The belief states of one HMM form a set with a shape that "
    "depends on the HMM.",
], LEFT, 4.5, W - 2 * LEFT, 2.5, size=18, bullets=True)

# 4. Setup -----------------------------------------------------------------------------------
s = slide("Setup",
          "The last 5,000 positions are used so that the model has at least 15,000 letters of "
          "context at every measurement.")
text(s, "Input to the model", LEFT, 1.6, 5, 0.4, size=16, color=GREY)
box(s, "F Q V F Q Q F V V Q F Q ...   (20,000 letters, one token each)", LEFT, 2.0, 7.6, 0.7,
    size=18)
text(s, [
    "The model receives the letters with no instruction and no fine-tuning.",
    "The paper defines 4 families of HMMs (Mess3, Arch, Wing, and Strata) with 10 parameter "
    "settings each, 40 HMMs in total. I sampled 10 sequences per HMM.",
    "All measurements use the last 5,000 positions of each sequence.",
    "At each position I recorded the probabilities that the model assigns to the next letter, "
    "and the residual stream after each of the 32 layers. The residual stream is the vector of "
    "2,560 numbers per position that each layer reads and updates.",
    "I wrote the code from the paper and fixed the criterion for each claim before the runs.",
], LEFT, 3.1, W - 2 * LEFT, 3.8, size=18, bullets=True)

# 5. Claim 1 ---------------------------------------------------------------------------------
s = slide("Claim 1: prediction of the next letter",
          "Each grey line is one HMM and shows the KL divergence of the k-HMM baseline as k "
          "increases. Each blue point is the model on one HMM, placed at the k with the same "
          "KL divergence.")
image(s, "use_a.png", LEFT, 1.6, h=5.2)
text(s, [
    "The error of a prediction is its KL divergence from the true next-letter probabilities, "
    "in nats.",
    "The reference is the k-HMM baseline of the paper, an observer that knows the HMM and sees "
    "only the last k letters.",
    "The KL divergence of the model was below that of the 1-HMM baseline for all 40 HMMs.",
    "The model was as accurate as a k-HMM baseline with k between 3.5 and 4.2 letters (median "
    "per family, range 1.9 to 9.0).",
    "The criterion was met.",
], 4.8, 1.8, W - 4.8 - LEFT, 4.8, size=18, bullets=True)

# 6. Claim 2, picture ------------------------------------------------------------------------
s = slide("Claim 2: linear readout of the belief state",
          "One sequence per family, 2,500 positions. The decoded positions were not in the "
          "training set of the probe. The colour of a point is its true belief state, so the "
          "same position has the same colour in both rows.")
image(s, "readout_ab.png", LEFT, 1.55, h=5.35)
text(s, [
    "A linear probe is a least-squares linear map from the residual stream at one layer to the "
    "belief state.",
    "The probe is fit on a subset of the positions and evaluated on the remaining positions.",
    "The top row shows the true belief states, and the bottom row shows the belief states "
    "decoded by the probe at the test positions.",
    "The decoded belief states reproduce the corners and edges of the true sets. The fine "
    "structure is blurred.",
], 8.4, 1.8, W - 8.4 - LEFT, 4.8, size=18, bullets=True)

# 7. Claim 2, numbers ------------------------------------------------------------------------
s = slide("Claim 2: comparison with the paper",
          "The first two columns use the random split of the paper. The third column and the "
          "null distribution are additions. Each point in the figure is one HMM.")
table(s, [
    ["Family", "R², paper", "R², reproduction", "R², blocked split"],
    ["Mess3", "0.987", "0.984", "0.979"],
    ["Arch", "0.908", "0.889", "0.845"],
    ["Wing", "0.993", "0.993", "0.986"],
    ["Strata", "0.995", "0.995", "0.988"],
], LEFT, 1.7, 7.0, [1.3, 1.5, 2.1, 2.1], size=16)
text(s, [
    "R² is the fraction of the variance of the belief state that the probe explains. Each "
    "value is the median over the 10 settings of a family, with 10 sequences per setting.",
    "The criterion (R² within 0.03 of the paper) was met.",
    "Neighbouring positions have nearly equal belief states. The blocked split, an addition, "
    "trains on one contiguous block and excludes its neighbours from the test set.",
    "The null distribution is the R² of the same probe after the belief states are shifted in "
    "time against the activations. All null values were below zero.",
], LEFT, 4.25, 7.0, 2.8, size=16, bullets=True, gap=8)
image(s, "readout_c.png", 8.2, 1.5, h=5.5)

# 8. Claim 3, method -------------------------------------------------------------------------
s = slide("Claim 3: edits of the belief state, method",
          "The target belief state comes from a second sequence of the same HMM. The edit is "
          "applied at one layer and at the last 10 positions before the measurement.")
text(s, "A high R² shows that the belief state can be computed from the residual stream. To "
        "test whether the model uses this representation, I wrote the belief state of a second "
        "sequence into the residual stream and measured the prediction.",
     LEFT, 1.6, W - 2 * LEFT, 0.9, size=18)
bw, bh, by = 2.6, 1.15, 2.95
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
    "that the target belief state implies.",
    "There are 120 measurement positions: 3 per sequence, 10 sequences per family, and 4 "
    "families.",
], LEFT, 4.5, W - 2 * LEFT, 2.5, size=18, bullets=True)

# 9. Claim 3, result -------------------------------------------------------------------------
s = slide("Claim 3: edits of the belief state, results",
          "Panel b shows the KL divergence to the target prediction against the edited layer, "
          "with the unedited range in grey. Panel c shows one point per position for edits in "
          "layers 22 to 31. The shaded column is the patch with a random belief state.")
image(s, "use_legend.png", LEFT, 1.5, w=7.2)
image(s, "use_bc.png", LEFT, 1.95, h=5.1)
text(s, [
    "Without an edit, the prediction was 0.30 to 0.41 nats from the target prediction.",
    "After a patch in the last third of the layers, the prediction was 0.007 to 0.010 nats "
    "from the target.",
    "After steering, the prediction was 0.015 to 0.027 nats from the target.",
    "A patch with a random belief state, the control, gave 0.12 to 0.32 nats.",
    "The criterion was met for the injected belief state. The criterion also required no "
    "decrease under the control, and this part was not met.",
], 8.3, 1.9, W - 8.3 - LEFT, 5.0, size=17, bullets=True)

# 10. Direction ------------------------------------------------------------------------------
s = slide("Addition: direction of the edit",
          "The horizontal axis is the distance of the probe readout from the target belief "
          "state after the edit. The vertical axis is the KL divergence to the target "
          "prediction. Two belief states are at most 2 apart, so points right of the dotted "
          "line have a readout outside the triangle.")
image(s, "use_legend.png", LEFT, 1.5, w=6.6)
image(s, "use_d.png", LEFT + 0.6, 1.95, h=5.1)
text(s, [
    "The steering edit moves the residual stream along the embedding. The probe gives a second "
    "direction, the smallest change of the residual stream that moves the probe readout to "
    "the target belief state.",
    "I applied an edit along the probe direction and an edit along a random direction, both "
    "with the norm of the steering edit.",
    "The edit along the probe direction moved the readout past the target, and the prediction "
    "did not change.",
    "The edit along the random direction changed neither the readout nor the prediction.",
    "At this norm, the prediction followed edits along the embedding and was unchanged by "
    "edits along the probe direction.",
], 7.6, 1.8, W - 7.6 - LEFT, 5.2, size=17, bullets=True)

# 11. Summary --------------------------------------------------------------------------------
s = slide("Summary")
table(s, [
    ["Claim", "Paper", "Reproduction on Qwen3.5-4B"],
    ["1. Prediction of the next letter", "KL divergence below the 1-HMM baseline",
     "Met for all 40 HMMs. The model matches a k-HMM baseline with k of 3.5 to 4.2."],
    ["2. Linear readout of the belief state", "R² of 0.987, 0.908, 0.993, and 0.995",
     "Met. R² of 0.984, 0.889, 0.993, and 0.995. All null values were below zero."],
    ["3. Edits of the belief state", "Figure only, no numbers",
     "Met for the injected belief state: 0.007 to 0.010 nats after a patch, 0.30 to 0.41 "
     "without an edit (120 positions). A random belief state also gave a decrease, to 0.12 to "
     "0.32 nats."],
    ["Addition: direction of the edit", "Not tested",
     "An edit along the probe direction moved the probe readout and did not change the "
     "prediction."],
], LEFT, 1.7, W - 2 * LEFT, [3.4, 3.4, W - 2 * LEFT - 6.8], size=16, row_h=0.85)

# 12. Limits ---------------------------------------------------------------------------------
s = slide("Limits and next steps")
text(s, "Limits", LEFT, 1.6, 5, 0.4, size=16, color=GREY)
text(s, [
    "The reproduction covers one of the six models of the paper.",
    "The edits use one parameter setting per family, with 30 positions each.",
    "The probe has 2,560 inputs and 1,000 training positions, so it fits the training "
    "positions exactly, and its null values are far below zero.",
    "The edit along the probe direction moved the readout more than ten times the distance to "
    "the target. An edit scaled to end at the target was not run.",
], LEFT, 2.05, W - 2 * LEFT, 2.7, size=18, bullets=True, gap=8)
text(s, "Next steps", LEFT, 4.85, 5, 0.4, size=16, color=GREY)
text(s, [
    "The scaled edit along the probe direction.",
    "The edits on all 40 HMMs, and a second model.",
], LEFT, 5.3, W - 2 * LEFT, 1.4, size=18, bullets=True, gap=8)

# 13. Additional reproductions ---------------------------------------------------------------
s = slide("Two further reproductions (partial)",
          "Both reproductions are outside the submitted project.")
table(s, [
    ["Paper", "Models", "Status"],
    ["Gurnee et al. (2026), When Models Manipulate Manifolds. The model represents the number "
     "of characters since the last line break and uses it to predict the next line break.",
     "Qwen2.5-1.5B and Qwen3-1.7B-Base, 1 data seed each",
     "Partly reproduced. The count representation met 3 of 4 and 2 of 4 criteria, the "
     "interventions met 1 of 4 on both models, and one attention head met both criteria on "
     "Qwen3-1.7B-Base."],
    ["Levinson (2026), Finding Belief Geometries with Sparse Autoencoders. Clusters of sparse "
     "autoencoder features are tested for the geometry of a belief state.",
     "Gemma-2-9B",
     "Not reproduced. 0 of 15 fits of the three published clusters passed the geometry test, "
     "and the steering test failed on 1 fit. The screen over all clusters is unfinished."],
], LEFT, 1.8, W - 2 * LEFT, [4.6, 2.7, W - 2 * LEFT - 7.3], size=15, row_h=1.4)

out = HERE / "belief_states_slides.pptx"
prs.save(out)
print(out, number, "slides")
