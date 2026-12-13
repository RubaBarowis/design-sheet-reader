"""
IDEA 2 - Handwritten digit recognition for automated data entry
================================================================
Reads the handwritten body measurements (e.g. "88", "70.5") that a designer
writes on a design sheet, so they can be entered automatically into the
AI pattern generator instead of being typed by hand.

Pipeline:
    measurement-box crop
      -> binarize (OpenCV Otsu)
      -> split into single characters (connected components, left-to-right)
      -> normalise every character the same way MNIST was made
         (20x20 box, centred by centre of mass in a 28x28 image)
      -> CNN classifier trained on MNIST
      -> join digits into a number (+ detect a decimal point)
"""
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mnist_io import load_mnist  # noqa: F401  (re-exported)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "digit_cnn.pt")


# ---------------------------------------------------------------- model
class DigitCNN(nn.Module):
    """Small LeNet-style CNN: 2 conv blocks + 2 fully-connected layers."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)   # 28x28 -> 28x28x32
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)  # after pool 14x14
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.drop = nn.Dropout(0.3)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(F.relu(self.bn1(self.conv2(x))), 2)   # 14x14
        x = F.relu(self.conv3(x))
        x = F.max_pool2d(F.relu(self.bn2(self.conv4(x))), 2)   # 7x7
        x = self.drop(torch.flatten(x, 1))
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x)


def load_model(path=MODEL_PATH):
    model = DigitCNN()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


# ---------------------------------------------------------------- preprocessing
def to_mnist_style(char_mask):
    """Turn one binary character (white ink on black) into a 28x28 MNIST-like image.

    MNIST digits were size-normalised to fit a 20x20 box (keeping aspect ratio)
    and then centred in 28x28 by their centre of mass. Doing exactly the same
    to our characters is what makes a model trained on MNIST work on new paper.
    """
    ys, xs = np.nonzero(char_mask)
    crop = char_mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    # estimate pen thickness: ink area / half the outline length
    cnts, _ = cv2.findContours(crop, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perim = sum(cv2.arcLength(c, True) for c in cnts)
    thickness = 2.0 * (crop > 0).sum() / max(perim, 1)
    # MNIST strokes are about 2.5 px thick in the 20 px box; only thicken pen
    # lines that would be thinner than that (thick lines keep their loops open)
    target = 2.5 / scale
    if thickness < 0.75 * target:
        k = max(1, int(round(target - thickness)))
        crop = cv2.dilate(crop, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), np.uint8)
    y0, x0 = (28 - nh) // 2, (28 - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = small
    m = cv2.moments(canvas)
    if m["m00"] > 0:  # shift centre of mass to the centre (14,14)
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        M = np.float32([[1, 0, 14 - cx], [0, 1, 14 - cy]])
        canvas = cv2.warpAffine(canvas, M, (28, 28))
    return canvas


def binarize(gray):
    """Ink -> 255, paper -> 0 using a light blur + Otsu threshold."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw


def segment_characters(bw):
    """Split a binary number image into characters, ordered left to right.

    Returns a list of (kind, mask, box) where kind is 'digit' or 'dot'.
    """
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 4:
            continue  # salt noise
        comps.append([x, y, w, h, area, [i]])
    if not comps:
        return []
    # merge pieces that overlap horizontally (a broken "5" or "7" written in 2 strokes)
    comps.sort(key=lambda c: c[0])
    max_h = max(c[3] for c in comps)
    merged = [comps[0]]
    for c in comps[1:]:
        p = merged[-1]
        overlap = min(p[0] + p[2], c[0] + c[2]) - max(p[0], c[0])
        vgap = max(p[1], c[1]) - min(p[1] + p[3], c[1] + c[3])   # <0 = overlapping
        if overlap > 0.4 * min(p[2], c[2]) and vgap < 0.2 * max_h:
            x0, y0 = min(p[0], c[0]), min(p[1], c[1])
            x1, y1 = max(p[0] + p[2], c[0] + c[2]), max(p[1] + p[3], c[1] + c[3])
            merged[-1] = [x0, y0, x1 - x0, y1 - y0, p[4] + c[4], p[5] + c[5]]
        else:
            merged.append(c)
    tallest = max(c[3] for c in merged)
    bottom = max(c[1] + c[3] for c in merged)
    big_areas = [c[4] for c in merged if c[3] >= 0.5 * tallest]
    typical = float(np.median(big_areas)) if big_areas else 0
    out = []
    for x, y, w, h, area, ids in merged:
        if h >= 0.25 * tallest and area < 0.06 * typical:
            continue  # thin stray mark / speck, too little ink for a digit
        if h < 0.25 * tallest:
            # tiny blob: a decimal point if it sits low on the line, else noise
            if y + h > bottom - 0.35 * tallest:
                out.append(("dot", None, (x, y, w, h)))
            continue
        mask = np.isin(lab[y:y + h, x:x + w], ids).astype(np.uint8) * 255
        out.append(("digit", mask, (x, y, w, h)))
    return out


# ---------------------------------------------------------------- inference
@torch.no_grad()
def classify(model, images28):
    """images28: list of 28x28 uint8 -> (digits, confidences)."""
    if not images28:
        return [], []
    x = torch.from_numpy(np.stack(images28)).float().div(255.0)
    x = ((x - 0.1307) / 0.3081).unsqueeze(1)  # same normalisation as training
    prob = F.softmax(model(x), dim=1)
    conf, pred = prob.max(1)
    return pred.tolist(), conf.tolist()


def read_number(model, crop_gray):
    """Read a handwritten number from a cropped measurement field.

    Returns dict(text, value, confidence, chars) - confidence is the lowest
    per-digit confidence, so one doubtful digit flags the whole number.
    """
    bw = binarize(crop_gray)
    chars = segment_characters(bw)
    digit_imgs = [to_mnist_style(m) for k, m, _ in chars if k == "digit"]
    preds, confs = classify(model, digit_imgs)
    text, it = "", iter(zip(preds, confs))
    for kind, _, _ in chars:
        text += "." if kind == "dot" else str(next(it)[0])
    text = text.strip(".")
    try:
        value = float(text) if text and text.count(".") <= 1 else None
    except ValueError:
        value = None
    return {
        "text": text,
        "value": value,
        "confidence": float(min(confs)) if confs else 0.0,
        "chars": [(c[0], c[2]) for c in chars],
        "mnist_inputs": digit_imgs,
    }
