"""
Command-line demo: run the full system on one photo (or a folder of photos).

    python demo.py samples/sheet_000.jpg
    python demo.py my_photo.jpg --out outputs

For every photo it saves, in outputs/:
    <name>_before_after.png  original photo | system result  (for the report)
    <name>_after.png         annotated, straightened sheet
    <name>_pattern.svg       draft "cut on fold" half piece with seam allowance
    <name>_result.json       measurements + garment outline for the capstone
"""
import argparse
import glob
import os

import cv2
import numpy as np

from src.pipeline import SheetReader


def side_by_side(before, after, height=1100):
    def fit(im):
        s = height / im.shape[0]
        return cv2.resize(im, (int(im.shape[1] * s), height), interpolation=cv2.INTER_AREA)
    b, a = fit(before), fit(after)
    bar = np.full((70, b.shape[1] + a.shape[1] + 20, 3), 255, np.uint8)
    cv2.putText(bar, "BEFORE: phone photo", (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (40, 40, 40), 2)
    cv2.putText(bar, "AFTER: layout + readings + garment outline", (b.shape[1] + 40, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (40, 40, 40), 2)
    gap = np.full((height, 20, 3), 255, np.uint8)
    return np.vstack([bar, np.hstack([b, gap, a])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="image files or folders")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    files = []
    for p in args.inputs:
        files += sorted(glob.glob(os.path.join(p, "*.jpg")) + glob.glob(os.path.join(p, "*.png"))) \
            if os.path.isdir(p) else [p]
    os.makedirs(args.out, exist_ok=True)
    reader = SheetReader()
    for f in files:
        img = cv2.imread(f)
        if img is None:
            print("cannot read", f)
            continue
        name = os.path.splitext(os.path.basename(f))[0]
        try:
            res = reader.process(img)
        except ValueError as e:
            print(f"{name}: {e}")
            continue
        cv2.imwrite(os.path.join(args.out, f"{name}_after.png"), res["annotated"])
        cv2.imwrite(os.path.join(args.out, f"{name}_before_after.png"), side_by_side(img, res["annotated"]))
        if res["svg"]:
            open(os.path.join(args.out, f"{name}_pattern.svg"), "w").write(res["svg"])
        open(os.path.join(args.out, f"{name}_result.json"), "w").write(res["json"])
        line = ", ".join(f"{k} {v['text'] or '-'}{'?' if v['status'] == 'please check' else ''}"
                         for k, v in res["readings"].items())
        print(f"{name}: {line}")


if __name__ == "__main__":
    main()
