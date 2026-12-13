"""
Generate filled-in design sheets that look like phone photos, with known
ground truth, to test the whole system end to end.

    python make_sample_sheets.py --n 60

* garment sketch: a hand-wobbled outline (dress / skirt / top / tunic)
* measurements: real handwritten digits taken from the MNIST *test* set
  (the CNN never saw them in training), so the true value of every box is known
* "phone photo": random perspective, rotation, uneven lighting, shadow,
  blur, noise and JPEG compression on a table-coloured background

Output: <out>/sheet_XXX.jpg + <out>/ground_truth.json

    python make_sample_sheets.py --n 60 --seed 7                         # dev set (used while tuning)
    python make_sample_sheets.py --n 60 --seed 2026 --out samples_test   # final, untouched test set
"""
import argparse
import json
import os

import cv2
import numpy as np

from make_template import make_template, value_cell, DRAW_BOX
from src.mnist_io import load_mnist
from src.layout import FIELDS

ROOT = os.path.dirname(os.path.abspath(__file__))

# half outlines (left side) as (distance from centre line, y) in 0..1 units
GARMENTS = {
    "dress": [(0.0, 0.00), (0.10, 0.00), (0.17, -0.02), (0.30, 0.03), (0.27, 0.16),
              (0.25, 0.20), (0.20, 0.38), (0.24, 0.50), (0.40, 1.00), (0.0, 1.00)],
    "skirt": [(0.0, 0.00), (0.22, 0.00), (0.23, 0.06), (0.30, 0.40), (0.42, 1.00), (0.0, 1.00)],
    "top":   [(0.0, 0.00), (0.09, 0.00), (0.15, -0.03), (0.28, 0.02), (0.48, 0.22),
              (0.40, 0.32), (0.28, 0.20), (0.27, 0.55), (0.30, 1.00), (0.0, 1.00)],
    "tunic": [(0.0, 0.04), (0.10, 0.00), (0.17, 0.00), (0.30, 0.05), (0.44, 0.42),
              (0.36, 0.45), (0.27, 0.24), (0.30, 1.00), (0.0, 1.00)],
}
RANGES = {"Bust": (78, 112), "Waist": (58, 96), "Hip": (84, 120), "Length": (45, 130),
          "Shoulder": (34, 46), "Sleeve": (15, 62)}
USES = {"dress": FIELDS, "skirt": ["Waist", "Hip", "Length"],
        "top": FIELDS, "tunic": ["Bust", "Waist", "Hip", "Length", "Shoulder"]}


def wobble_line(img, pts, rng, thickness):
    """Draw a polyline like a hand-drawn pen line (small random jitter)."""
    dense = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        n = max(2, int(np.hypot(x1 - x0, y1 - y0) / 8))
        for t in np.linspace(0, 1, n, endpoint=False):
            dense.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    dense = np.array(dense)
    noise = np.cumsum(rng.normal(0, 0.6, dense.shape), 0)
    noise -= np.linspace(0, 1, len(dense))[:, None] * noise[-1]  # close the loop
    dense = (dense + noise).astype(np.int32)
    cv2.polylines(img, [dense], True, 25, thickness, cv2.LINE_AA)


def draw_garment(sheet, kind, rng):
    x0, y0, x1, y1 = DRAW_BOX
    cx = (x0 + x1) / 2 + rng.uniform(-30, 30)
    top = y0 + rng.uniform(90, 180)
    height = rng.uniform(0.70, 0.85) * (y1 - top - 40)
    max_dx = max(dx for dx, _ in GARMENTS[kind])
    # keep the whole garment inside the frame with a margin
    width = min(height * rng.uniform(0.85, 1.05),
                rng.uniform(0.78, 0.9) * ((x1 - x0) - 80) / (2 * max_dx))
    half = [(cx - dx * width, top + dy * height) for dx, dy in GARMENTS[kind]]
    full = half + [(2 * cx - x, y) for x, y in reversed(half[1:-1])]
    wobble_line(sheet, full, rng, int(rng.integers(3, 6)))
    if kind in ("dress", "tunic"):  # a few inner design lines (darts / waist seam)
        wy = top + 0.38 * height if kind == "dress" else top + 0.6 * height
        cv2.line(sheet, (int(cx - 0.2 * width), int(wy)), (int(cx + 0.2 * width), int(wy)), 60, 2)


def write_number(sheet, value_text, cell, digits_by_class, rng, images):
    x0, y0, x1, y1 = cell
    h = int(rng.uniform(55, 78))
    glyphs = []
    for ch in value_text:
        if ch == ".":
            g = np.zeros((h, h // 4), np.uint8)
            r = max(3, h // 14)
            cv2.circle(g, (h // 8, h - r - 6), r, 255, -1)
        else:
            idx = rng.choice(digits_by_class[int(ch)])
            g = cv2.resize(images[idx], (h, h), interpolation=cv2.INTER_CUBIC)
            cols = np.nonzero(g.max(0) > 40)[0]
            g = g[:, max(cols.min() - 2, 0):cols.max() + 3]
        glyphs.append(g)
        glyphs.append(np.zeros((h, int(rng.uniform(4, 12))), np.uint8))
    word = np.hstack(glyphs[:-1])
    if word.shape[1] > (x1 - x0) - 16:
        s = ((x1 - x0) - 16) / word.shape[1]
        word = cv2.resize(word, None, fx=s, fy=s)
    wh, ww = word.shape
    ox = int(x0 + rng.uniform(8, max(9, (x1 - x0) - ww - 8)))
    oy = int(y0 + rng.uniform(10, max(11, (y1 - y0) - wh - 10)))
    roi = sheet[oy:oy + wh, ox:ox + ww]
    ink = 255 - word.astype(np.float32) / 255 * 225
    sheet[oy:oy + wh, ox:ox + ww] = np.minimum(roi, ink).astype(np.uint8)


def photograph(sheet, rng):
    """Simulate a phone photo of the paper lying on a table."""
    H, W = sheet.shape
    pad = 160
    bg = np.zeros((H + 2 * pad, W + 2 * pad, 3), np.uint8)
    base = np.array([rng.uniform(60, 120), rng.uniform(90, 140), rng.uniform(120, 170)])
    bg[:] = base
    bg = cv2.add(bg, rng.normal(0, 8, bg.shape).astype(np.int8), dtype=cv2.CV_8U)
    paper = cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR)
    paper = (paper * np.array([rng.uniform(.9, 1), rng.uniform(.92, 1), 1.0])).astype(np.uint8)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    j = lambda: rng.uniform(-70, 70)
    dst = np.float32([[pad + j(), pad + j()], [pad + W + j(), pad + j()],
                      [pad + W + j(), pad + H + j()], [pad + j(), pad + H + j()]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(paper, M, (bg.shape[1], bg.shape[0]))
    mask = cv2.warpPerspective(np.full((H, W), 255, np.uint8), M, (bg.shape[1], bg.shape[0]))
    photo = np.where(mask[..., None] > 0, warped, bg)
    # uneven lighting: a soft gradient + a soft shadow blob
    yy, xx = np.mgrid[0:photo.shape[0], 0:photo.shape[1]].astype(np.float32)
    ang = rng.uniform(0, np.pi * 2)
    grad = (np.cos(ang) * xx + np.sin(ang) * yy)
    grad = (grad - grad.min()) / (grad.max() - grad.min())
    light = 0.72 + 0.28 * grad
    sx, sy = rng.uniform(0, photo.shape[1]), rng.uniform(0, photo.shape[0])
    light *= 1 - 0.18 * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * 350 ** 2))
    photo = np.clip(photo * light[..., None], 0, 255).astype(np.uint8)
    photo = cv2.GaussianBlur(photo, (0, 0), rng.uniform(0.6, 1.4))
    photo = cv2.add(photo, rng.normal(0, 4, photo.shape).astype(np.int8), dtype=cv2.CV_8U)
    scale = rng.uniform(0.8, 1.0)
    photo = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(70, 92))])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def random_value(name, rng):
    lo, hi = RANGES[name]
    v = rng.integers(lo, hi + 1)
    return f"{v}.5" if rng.random() < 0.2 else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="samples", help="samples (dev set) or samples_test (final test set)")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    images, labels = load_mnist(os.path.join(ROOT, "data", "mnist"), "test")
    by_class = {c: np.nonzero(labels == c)[0] for c in range(10)}
    template = np.array(make_template())
    out = os.path.join(ROOT, args.out)
    os.makedirs(out, exist_ok=True)
    truth = {}
    kinds = list(GARMENTS)
    for i in range(args.n):
        sheet = template.copy()
        kind = kinds[i % len(kinds)]
        draw_garment(sheet, kind, rng)
        vals = {}
        for k, name in enumerate(FIELDS):
            if name in USES[kind]:
                vals[name] = random_value(name, rng)
                write_number(sheet, vals[name], value_cell(k), by_class, rng, images)
        name = f"sheet_{i:03d}.jpg"
        cv2.imwrite(os.path.join(out, name), photograph(sheet, rng))
        truth[name] = {"garment": kind, "measurements": vals}
    json.dump(truth, open(os.path.join(out, "ground_truth.json"), "w"), indent=2)
    print(f"wrote {args.n} sheets to {out}")


if __name__ == "__main__":
    main()
