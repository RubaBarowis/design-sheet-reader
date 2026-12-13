"""
Website prototype for the live demo: the first screen of our capstone
"AI Sewing-Pattern Generator", powered by this project's computer vision.

    python server.py            -> open http://127.0.0.1:8000

The page (website/index.html) sends a photo to /api/read. The server runs the
same pipeline as app.py (Idea 1 layout analysis + Idea 2 digit recognition)
and returns the analysed sheet, every reading with its confidence, the 28x28
images the CNN saw, and a draft pattern piece. If the designer corrects a
value, /api/pattern redraws the piece with the corrected measurements.
"""
import base64
import json
import os
import uuid

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src import layout as L
from src.pipeline import SheetReader

ROOT = os.path.dirname(os.path.abspath(__file__))
app = FastAPI(title="Sketch2Pattern demo")
reader = SheetReader()
SESSIONS = {}          # result id -> garment outline (kept in memory for corrections)


def jpg_b64(img, width=None, quality=85):
    if width and img.shape[1] > width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])),
                         interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def png_b64(img):
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def pattern_info(garment, measurements, seam_cm=1.0):
    """Draft half piece + outline, scaled by the Length measurement."""
    length = measurements.get("Length")
    svg, _, _, cm_per_px = L.half_piece_svg(garment, length_cm=length, seam_cm=seam_cm)
    gx, gy, gw, gh = garment["bbox"]
    unit = cm_per_px or 1
    poly = garment["poly"].reshape(-1, 2).astype(float)
    pts = (poly - poly.min(0)) * unit
    data = {
        "measurements_cm": measurements,
        "garment_outline": {
            "units": "cm" if cm_per_px else "px",
            "points": [[round(a, 1), round(b, 1)] for a, b in pts],
            "width": round(gw * unit, 1),
            "height": round(gh * unit, 1),
            "symmetry_score": round(garment["symmetry"], 3),
            "cut_on_fold_suggested": garment["symmetry"] > 0.85,
            "seam_allowance_cm": seam_cm,
        },
    }
    return {
        "svg": svg,
        "scaled": bool(cm_per_px),
        "width_cm": round(gw * unit, 1) if cm_per_px else None,
        "height_cm": round(gh * unit, 1) if cm_per_px else None,
        "mm_per_px": round(cm_per_px * 10, 2) if cm_per_px else None,
        "json": json.dumps(data, indent=2),
    }


@app.post("/api/read")
async def read_sheet(file: UploadFile = File(...)):
    raw = np.frombuffer(await file.read(), np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "That file is not an image.")
    try:
        res = reader.process(img)
    except ValueError as e:
        raise HTTPException(422, str(e))

    readings = []
    for name in L.FIELDS:
        r = res["readings"][name]
        readings.append({
            "name": name,
            "text": r.get("text", ""),
            "value": r.get("value"),
            "confidence": round(float(r.get("confidence", 0)), 3),
            "status": r.get("status"),
            "reason": r.get("reason", ""),
            "digits": [png_b64(255 - m) for m in r.get("mnist_inputs", [])],
        })

    out = {
        "id": None,
        "page_found_by": res["page_found_by"],
        "boxes_found": len(res["layout"]["cells"]),
        "photo": jpg_b64(img, width=900),
        "analysed": jpg_b64(res["annotated"], width=900),
        "readings": readings,
        "garment": None,
    }
    g = res["garment"]
    if g is not None:
        rid = uuid.uuid4().hex[:12]
        SESSIONS[rid] = g
        if len(SESSIONS) > 50:                       # keep memory small
            SESSIONS.pop(next(iter(SESSIONS)))
        out["id"] = rid
        measurements = {x["name"]: x["value"] for x in readings}
        out["garment"] = {"symmetry": round(g["symmetry"], 3),
                          "cut_on_fold": g["symmetry"] > 0.85,
                          **pattern_info(g, measurements)}
    return out


class PatternRequest(BaseModel):
    id: str
    measurements: dict
    seam_cm: float = 1.0


@app.post("/api/pattern")
def redraw_pattern(req: PatternRequest):
    g = SESSIONS.get(req.id)
    if g is None:
        raise HTTPException(404, "Please read the sheet again.")
    clean = {k: (float(v) if v not in (None, "") else None) for k, v in req.measurements.items()}
    return pattern_info(g, clean, req.seam_cm)


@app.get("/api/examples")
def examples():
    folder = os.path.join(ROOT, "samples_test")
    if not os.path.isdir(folder):
        return []
    return [f"/samples_test/{f}" for f in ["sheet_000.jpg", "sheet_002.jpg", "sheet_005.jpg", "sheet_009.jpg"]
            if os.path.exists(os.path.join(folder, f))]


@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "website", "index.html"))


for name in ("samples_test", "template"):
    if os.path.isdir(os.path.join(ROOT, name)):
        app.mount(f"/{name}", StaticFiles(directory=os.path.join(ROOT, name)), name=name)

if __name__ == "__main__":
    print("Open http://127.0.0.1:8000 in Chrome or Edge")
    uvicorn.run(app, host="127.0.0.1", port=8000)
