"""
Evaluate Idea 1 (generic layout analysis) on the public PubLayNet dataset.

    python eval_layout.py [--data data/publaynet_samples]

PubLayNet (IBM, 360k+ pages, CDLA-Permissive licence) labels every region of a
document page as text / title / list / table / figure. We use the 20
annotated example pages that IBM publishes in the PubLayNet GitHub repo
(full dataset: https://github.com/ibm-aur-nlp/PubLayNet - same json format,
so the script runs unchanged on the full validation set).

We map the labels to our two classes:
    TEXT    <- text, title, list
    FIGURE  <- figure, table      (non-paragraph graphic regions)

Metrics
    * region detection: a ground-truth region is "found" if a predicted
      region overlaps it with IoU >= 0.5 (standard COCO-style threshold)
    * classification accuracy of the found regions
    * pixel-level F1 per class (how much of the page area gets the right label)
Outputs: results/layout_metrics.json, results/layout_examples.png
"""
import argparse
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.layout import analyze_layout, draw_regions

ROOT = os.path.dirname(os.path.abspath(__file__))
MAP = {1: "text", 2: "text", 3: "text", 4: "figure", 5: "figure"}
NAMES = {1: "text", 2: "title", 3: "list", 4: "table", 5: "figure"}


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter + 1e-9)


def label_map(shape, regions):
    m = np.zeros(shape, np.uint8)            # 0 background, 1 text, 2 figure
    for r in sorted(regions, key=lambda r: r[1] == "figure"):  # figure painted last
        x, y, w, h = [int(round(v)) for v in r[0]]
        m[y:y + h, x:x + w] = 1 if r[1] == "text" else 2
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "publaynet_samples"))
    ap.add_argument("--ann", default="samples.json")
    args = ap.parse_args()
    coco = json.load(open(os.path.join(args.data, args.ann)))
    anns = {}
    for a in coco["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)

    found = total = correct = 0
    per_cat = {n: [0, 0] for n in NAMES.values()}      # found, total
    conf = np.zeros((2, 2), int)                         # rows true text/figure
    pix_tp = np.zeros(3)
    pix_fp = np.zeros(3)
    pix_fn = np.zeros(3)
    n_pred = matched_pred = 0
    examples = []
    for im in coco["images"]:
        img = cv2.imread(os.path.join(args.data, im["file_name"]))
        regions, _ = analyze_layout(img)
        preds = [(r["box"], r["label"]) for r in regions]
        gts = [(a["bbox"], MAP[a["category_id"]], NAMES[a["category_id"]])
               for a in anns.get(im["id"], [])]
        n_pred += len(preds)
        used = set()
        for box, cls, name in gts:
            total += 1
            per_cat[name][1] += 1
            if not preds:
                continue
            ious = [iou(box, p[0]) for p in preds]
            j = int(np.argmax(ious))
            if ious[j] >= 0.5:
                found += 1
                per_cat[name][0] += 1
                used.add(j)
                t, p = int(cls == "figure"), int(preds[j][1] == "figure")
                conf[t, p] += 1
                correct += t == p
        matched_pred += len(used)
        g = label_map(img.shape[:2], [(b, c) for b, c, _ in gts])
        p = label_map(img.shape[:2], preds)
        for c in (1, 2):
            pix_tp[c] += np.sum((g == c) & (p == c))
            pix_fp[c] += np.sum((g != c) & (p == c))
            pix_fn[c] += np.sum((g == c) & (p != c))
        if len(examples) < 4 and any(c == "figure" for _, c, _ in gts):
            vis = draw_regions(img, regions)
            for b, c, _ in gts:
                x, y, w, h = [int(v) for v in b]
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 0), 1)
            examples.append(vis)

    f1 = {}
    for c, name in [(1, "text"), (2, "figure")]:
        pr = pix_tp[c] / max(pix_tp[c] + pix_fp[c], 1)
        rc = pix_tp[c] / max(pix_tp[c] + pix_fn[c], 1)
        f1[name] = dict(precision=round(pr, 3), recall=round(rc, 3),
                        f1=round(2 * pr * rc / max(pr + rc, 1e-9), 3))
    res = {
        "pages": len(coco["images"]),
        "gt_regions": total,
        "region_detection_recall@IoU0.5": round(found / total, 3),
        "region_detection_precision@IoU0.5": round(matched_pred / max(n_pred, 1), 3),
        "classification_accuracy_of_detected": round(correct / max(found, 1), 3),
        "confusion_true_rows_text_figure": conf.tolist(),
        "detection_recall_per_category": {k: f"{v[0]}/{v[1]}" for k, v in per_cat.items()},
        "pixel_level": f1,
    }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "results", "layout_metrics.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))

    if examples:
        fig, axs = plt.subplots(1, len(examples), figsize=(4 * len(examples), 5.4))
        axs = np.atleast_1d(axs)
        for a, e in zip(axs, examples):
            a.imshow(cv2.cvtColor(e, cv2.COLOR_BGR2RGB))
            a.axis("off")
        fig.suptitle("PubLayNet pages - blue: predicted TEXT, red: predicted FIGURE, "
                     "thin black: ground truth", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "results", "layout_examples.png"), dpi=130)


if __name__ == "__main__":
    main()
