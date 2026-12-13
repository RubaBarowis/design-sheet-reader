"""
Full system = Idea 1 (layout analysis) + Idea 2 (handwritten digit recognition).

    phone photo of a design sheet
      -> [Idea 1] find + straighten the page, find the drawing frame,
                  the measurement table and the printed text
      -> [Idea 2] read the handwritten number in every measurement box
      -> [Idea 1] extract the garment silhouette; use the Length that Idea 2
                  read to convert pixels to centimetres -> draft half piece
      -> JSON that the capstone's AI pattern generator can consume
"""
import json

import cv2
import numpy as np

from . import layout as L
from .digits import load_model, read_number

REVIEW_THRESHOLD = 0.80   # below this confidence the user is asked to check
# realistic adult body / garment measurements in cm (sanity check)
PLAUSIBLE_CM = {"Bust": (60, 160), "Waist": (40, 150), "Hip": (60, 170),
                "Length": (20, 200), "Shoulder": (25, 60), "Sleeve": (5, 90)}


class SheetReader:
    def __init__(self, model_path=None):
        self.model = load_model(model_path) if model_path else load_model()

    def process(self, img_bgr):
        sheet, corners, how = L.warp_sheet(img_bgr)
        gray = cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY)
        lay = L.understand_sheet(sheet)
        if lay is None:
            raise ValueError("Could not find the design-sheet layout. Use the printed template "
                             "and make sure all 4 corner squares are in the photo.")

        # ---- Idea 2: read every measurement box
        readings = {}
        for name in L.FIELDS:
            box = lay["cells"].get(name)
            if box is None:
                readings[name] = dict(text="", value=None, confidence=0.0, status="not found")
                continue
            x, y, w, h = box
            m = 10                                   # stay clear of the printed border
            crop = gray[y + m:y + h - m, x + m:x + w - m]
            if (L.binarize_page(crop) > 0).mean() < 0.004:
                readings[name] = dict(text="", value=None, confidence=1.0, status="empty",
                                      mnist_inputs=[])
                continue
            r = read_number(self.model, crop)
            lo, hi = PLAUSIBLE_CM[name]
            if r["value"] is None or r["text"].count(".") > 1:
                r["status"], r["reason"] = "please check", "not a valid number"
            elif not lo <= r["value"] <= hi:
                r["status"], r["reason"] = "please check", f"outside realistic range {lo}-{hi} cm"
            elif r["confidence"] < REVIEW_THRESHOLD:
                r["status"], r["reason"] = "please check", f"low confidence {r['confidence']:.2f}"
            else:
                r["status"], r["reason"] = "ok", ""
            readings[name] = r

        # ---- Idea 1: garment outline + scale from the Length measurement
        garment = L.extract_garment(gray, lay["drawing"])
        length_cm = readings.get("Length", {}).get("value")
        svg = cm_per_px = None
        if garment is not None:
            svg, _, _, cm_per_px = L.half_piece_svg(garment, length_cm=length_cm)

        result = dict(page_found_by=how, sheet=sheet, layout=lay, readings=readings,
                      garment=garment, svg=svg, cm_per_px=cm_per_px)
        result["annotated"] = self.annotate(result)
        result["json"] = self.to_json(result)
        return result

    # ------------------------------------------------------------------ output
    @staticmethod
    def to_json(res):
        g = res["garment"]
        cmpp = res["cm_per_px"]
        out = {
            "measurements_cm": {k: v.get("value") for k, v in res["readings"].items()},
            "confidence": {k: round(v.get("confidence", 0), 3) for k, v in res["readings"].items()},
            "needs_review": [k for k, v in res["readings"].items() if v.get("status") == "please check"],
        }
        if g is not None:
            poly = g["poly"].reshape(-1, 2).astype(float)
            ox = poly[:, 0].min()
            oy = poly[:, 1].min()
            pts = (poly - [ox, oy]) * (cmpp or 1)
            out["garment_outline"] = {
                "units": "cm" if cmpp else "px",
                "points": [[round(a, 1), round(b, 1)] for a, b in pts],
                "width": round(g["bbox"][2] * (cmpp or 1), 1),
                "height": round(g["bbox"][3] * (cmpp or 1), 1),
                "symmetry_score": round(g["symmetry"], 3),
                "cut_on_fold_suggested": g["symmetry"] > 0.85,
            }
        text = json.dumps(out, indent=2)
        # keep every [x, y] point on one line so the JSON stays readable
        import re
        return re.sub(r"\[\s+(-?[\d.]+),\s+(-?[\d.]+)\s+\]", r"[\1, \2]", text)

    @staticmethod
    def annotate(res):
        """'After' image: layout boxes, readings and garment outline."""
        lay = res["layout"]
        regions = [dict(box=lay["drawing"], label="drawing", name="garment drawing")]
        for k, b in lay["cells"].items():
            regions.append(dict(box=b, label="measurement", name=k))
        regions += [r for r in lay["text_regions"] if r["label"] != "label"]
        vis = L.draw_regions(res["sheet"], regions)
        g = res["garment"]
        if g is not None:
            overlay = vis.copy()
            cv2.drawContours(overlay, [g["contour"]], -1, (60, 60, 230), -1)
            vis = cv2.addWeighted(overlay, 0.25, vis, 0.75, 0)
            cv2.drawContours(vis, [g["contour"]], -1, (30, 30, 220), 3)
            ax = int(g["offset"][0] + g["axis_x"])
            y0 = g["offset"][1] + g["bbox"][1]
            for yy in range(y0, y0 + g["bbox"][3], 24):
                cv2.line(vis, (ax, yy), (ax, yy + 12), (30, 30, 220), 2)
            if res["cm_per_px"]:
                w_cm = g["bbox"][2] * res["cm_per_px"]
                h_cm = g["bbox"][3] * res["cm_per_px"]
                cv2.putText(vis, f"{w_cm:.0f} x {h_cm:.0f} cm", (lay["drawing"][0] + 15, lay["drawing"][1] + 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 220), 2, cv2.LINE_AA)
        for k, b in lay["cells"].items():
            r = res["readings"][k]
            x, y, w, h = b
            txt = r["text"] if r["text"] else "-"
            col = (30, 140, 30) if r["status"] in ("ok", "empty") else (0, 120, 255)
            cv2.rectangle(vis, (x + w + 6, y + 30), (x + w + 86, y + 80), (255, 255, 255), -1)
            cv2.putText(vis, txt, (x + w + 8, y + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
            if r["status"] == "please check":
                cv2.putText(vis, "check?", (x + w + 8, y + 98), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        return vis
