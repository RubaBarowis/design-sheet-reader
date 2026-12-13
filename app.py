"""
Live demo web app (Gradio).

    python app.py            -> open http://127.0.0.1:7860

Take a photo of a filled-in design sheet with the webcam (or upload one) and
the app shows every step of the system:
    1. straightened page + layout analysis      (Idea 1)
    2. measurements read from handwriting       (Idea 2)
    3. what the CNN actually sees (28x28 MNIST-style inputs)
    4. draft "cut on fold" half piece + JSON for the capstone pattern generator
"""
import os

import cv2
import gradio as gr
import numpy as np

from src.pipeline import SheetReader

ROOT = os.path.dirname(os.path.abspath(__file__))
reader = SheetReader()


def digit_strip(readings):
    """Row per field showing the 28x28 images the CNN classified."""
    rows = []
    for name, r in readings.items():
        ims = r.get("mnist_inputs") or []
        label = np.full((56, 150), 255, np.uint8)
        cv2.putText(label, name, (5, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2)
        tiles = [cv2.resize(255 - m, (56, 56), interpolation=cv2.INTER_NEAREST) for m in ims]
        tiles += [np.full((56, 56), 235, np.uint8)] * (5 - len(tiles))
        row = np.hstack([label] + [np.pad(t, ((0, 0), (2, 2)), constant_values=255) for t in tiles[:5]])
        rows.append(np.pad(row, ((2, 2), (0, 0)), constant_values=255))
    return np.vstack(rows)


def run(image):
    if image is None:
        return None, [], None, None, "Upload or capture a photo first."
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    try:
        res = reader.process(bgr)
    except ValueError as e:
        return None, [], None, None, f"⚠️ {e}"
    table = []
    for name, r in res["readings"].items():
        status = {"ok": "✅ ok", "empty": "— empty", "please check": "⚠️ please check"}.get(r["status"], r["status"])
        reason = r.get("reason", "")
        table.append([name, r["text"] or "", f"{r.get('confidence', 0):.2f}" if r["text"] else "",
                      status + (f" ({reason})" if reason else "")])
    svg_path = None
    if res["svg"]:
        svg_path = os.path.join(ROOT, "outputs", "live_pattern.svg")
        os.makedirs(os.path.dirname(svg_path), exist_ok=True)
        open(svg_path, "w").write(res["svg"])
    g = res["garment"]
    summary = (f"Page found using: **{res['page_found_by']}**  \n"
               f"Measurement boxes found: **{len(res['layout']['cells'])}/6**  \n")
    if g is not None:
        summary += f"Garment symmetry: **{g['symmetry'] * 100:.0f}%** → cut on fold suggested: " \
                   f"**{'yes' if g['symmetry'] > 0.85 else 'no'}**  \n"
    if res["cm_per_px"]:
        summary += f"Scale from Length: **{res['cm_per_px'] * 10:.2f} mm per pixel**"
    else:
        summary += "Length not read → outline kept in pixels"
    return (cv2.cvtColor(res["annotated"], cv2.COLOR_BGR2RGB), table,
            digit_strip(res["readings"]), svg_path, summary + "\n\n```json\n" + res["json"][:1500] + "\n```")


examples = [[os.path.join(ROOT, "samples_test", f"sheet_{i:03d}.jpg")] for i in (0, 2, 5, 9)]

with gr.Blocks(title="Design Sheet Reader - CV front end") as demo:
    gr.Markdown("# ✂️ Design Sheet Reader\n"
                "Computer-vision front end for our capstone **AI Sewing-Pattern Generator**. "
                "Idea 1: document layout analysis · Idea 2: handwritten digit recognition (CNN, MNIST).")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(label="BEFORE - photo of the design sheet", sources=["upload", "webcam"],
                           type="numpy", height=520)
            btn = gr.Button("Read sheet", variant="primary")
            gr.Examples(examples, inputs=inp)
        with gr.Column(scale=1):
            out = gr.Image(label="AFTER - layout, readings and garment outline", height=520)
    with gr.Row():
        tab = gr.Dataframe(headers=["Measurement", "Read (cm)", "Confidence", "Status"],
                           label="Idea 2 - handwritten measurements")
        strip = gr.Image(label="What the CNN sees (28x28 inputs)", height=380)
    with gr.Row():
        svg = gr.File(label="Draft half piece (SVG, cut on fold)")
        info = gr.Markdown()
    btn.click(run, inp, [out, tab, strip, svg, info])
    inp.change(run, inp, [out, tab, strip, svg, info])

if __name__ == "__main__":
    demo.launch()
