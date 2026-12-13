"""
Create the printable design-sheet template (PNG + PDF, A4).

    python make_template.py      -> template/design_sheet_template.png / .pdf

The designer draws the FRONT view of the garment in the big frame and
writes body measurements (cm) in the table. The 4 black corner squares let
the computer-vision pipeline find and straighten the page in a phone photo.
"""
import os

from PIL import Image, ImageDraw, ImageFont

from src.layout import FIELDS, SHEET_W, SHEET_H, MARKER_INSET, TABLE_Y0, HEADER_H, ROW_H

ROOT = os.path.dirname(os.path.abspath(__file__))
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# geometry (pixels at 150 dpi) - shared with make_sample_sheets.py
DRAW_BOX = (90, 250, 790, 1560)          # x0, y0, x1, y1
TABLE_X = (830, 1000, 1150)              # label column | value column


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_B if bold else FONT, size)
    except OSError:
        return ImageFont.load_default()


def value_cell(i):
    """Pixel box of the i-th measurement value cell (for sample generation)."""
    y0 = TABLE_Y0 + HEADER_H + i * ROW_H
    return (TABLE_X[1], y0, TABLE_X[2], y0 + ROW_H)


def make_template():
    img = Image.new("L", (SHEET_W, SHEET_H), 255)
    d = ImageDraw.Draw(img)
    m, s = MARKER_INSET, 20
    for cx, cy in [(m, m), (SHEET_W - m, m), (SHEET_W - m, SHEET_H - m), (m, SHEET_H - m)]:
        d.rectangle([cx - s, cy - s, cx + s, cy + s], fill=0)

    d.text((90, 95), "DESIGN SHEET  -  Pattern Request", font=font(44, True), fill=0)
    d.text((92, 170), "Designer: ____________________     Garment: ____________________",
           font=font(22), fill=60)

    x0, y0, x1, y1 = DRAW_BOX
    d.rectangle(DRAW_BOX, outline=0, width=4)
    d.text((x0 + 10, y1 + 12), "Draw the FRONT view: one closed outline, centred, dark pen.",
           font=font(20), fill=90)

    tx0, tx1, tx2 = TABLE_X
    ty_end = TABLE_Y0 + HEADER_H + len(FIELDS) * ROW_H
    d.rectangle([tx0, TABLE_Y0, tx2, ty_end], outline=0, width=4)
    d.line([tx1, TABLE_Y0, tx1, ty_end], fill=0, width=4)
    d.line([tx0, TABLE_Y0 + HEADER_H, tx2, TABLE_Y0 + HEADER_H], fill=0, width=4)
    d.text((tx0 + 12, TABLE_Y0 + 25), "Measure", font=font(24, True), fill=0)
    d.text((tx1 + 45, TABLE_Y0 + 25), "cm", font=font(24, True), fill=0)
    for i, name in enumerate(FIELDS):
        yy = TABLE_Y0 + HEADER_H + i * ROW_H
        if i:
            d.line([tx0, yy, tx2, yy], fill=0, width=4)
        d.text((tx0 + 12, yy + 45), name, font=font(24), fill=0)

    notes = ["Write each number", "large and clear", "inside its box.",
             "Decimals allowed", "(e.g. 70.5).", "", "Length = top of the",
             "garment to the hem."]
    for i, t in enumerate(notes):
        d.text((tx0, ty_end + 30 + i * 30), t, font=font(20), fill=90)

    d.text((90, 1640), "Capstone: AI Sewing-Pattern Generator  |  Computer-vision front end",
           font=font(18), fill=120)
    return img


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "template"), exist_ok=True)
    t = make_template()
    t.save(os.path.join(ROOT, "template", "design_sheet_template.png"))
    t.convert("RGB").save(os.path.join(ROOT, "template", "design_sheet_template.pdf"),
                          resolution=150)
    print("template saved")
