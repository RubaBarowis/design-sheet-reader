"""
IDEA 1 - Document layout analysis for information extraction
=============================================================
Understands the layout of a fashion *design sheet* (a page with a garment
sketch + a table of handwritten measurements) photographed with a phone.

Part A - generic layout analysis (works on any document page, evaluated on
         the public PubLayNet dataset):
            binarize -> morphological dilation joins letters into blocks
            -> connected components = regions -> each region is classified
            as TEXT or FIGURE from simple, explainable features.

Part B - design-sheet understanding (built on Part A + classic OpenCV):
            1. find the paper and fix the perspective (4-point warp)
            2. detect the ruled table + drawing frame with line morphology
            3. pick the measurement cells (handed to Idea 2 to be read)
            4. extract the garment silhouette from the drawing frame
               -> outline polygon, cut-on-fold half piece, seam allowance
"""
import cv2
import numpy as np

# order of the rows in the measurement table on the design-sheet template
FIELDS = ["Bust", "Waist", "Hip", "Length", "Shoulder", "Sleeve"]
SHEET_W, SHEET_H = 1240, 1754            # A4 at 150 dpi after warping
# template geometry of the measurement table (see make_template.py)
TABLE_Y0, HEADER_H, ROW_H = 250, 80, 120


# =====================================================================
# Part A: generic layout analysis
# =====================================================================
def binarize_page(gray):
    """Ink = 255. Adaptive threshold copes with uneven light in phone photos."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    bw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 35, 15)
    # remove isolated specks
    return cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def estimate_text_height(bw):
    """Median height of character-sized components = typical letter height."""
    n, _, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    h = st[1:, cv2.CC_STAT_HEIGHT]
    a = st[1:, cv2.CC_STAT_AREA]
    h = h[(a > 8) & (h < bw.shape[0] * 0.05)]
    return float(np.median(h)) if len(h) else 10.0


def region_features(bw_region, text_h):
    """Explainable statistics of a region (shown in the demo / slides)."""
    h, w = bw_region.shape
    n, _, st, _ = cv2.connectedComponentsWithStats(bw_region, 8)
    st = st[1:]
    st = st[st[:, cv2.CC_STAT_AREA] > 3]
    density = float(bw_region.mean() / 255.0)
    if len(st) == 0:
        return dict(density=density, n_cc=0, big_frac=0.0, h=int(h), w=int(w))
    ch = st[:, cv2.CC_STAT_HEIGHT]
    area = st[:, cv2.CC_STAT_AREA]
    big = float(area[ch > 2.5 * text_h].sum() / max(area.sum(), 1))
    return dict(density=round(density, 3), n_cc=int(len(st)), big_frac=round(big, 3),
                h=int(h), w=int(w))


def _merge_boxes(boxes, gap=0):
    """Repeatedly merge boxes that overlap (or are closer than `gap`)."""
    boxes = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out = []
        while boxes:
            a = boxes.pop()
            i = 0
            while i < len(boxes):
                b = boxes[i]
                if (a[0] - gap < b[0] + b[2] and b[0] - gap < a[0] + a[2] and
                        a[1] - gap < b[1] + b[3] and b[1] - gap < a[1] + a[3]):
                    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
                    a = [x0, y0, x1 - x0, y1 - y0]
                    boxes.pop(i)
                    changed = True
                else:
                    i += 1
            out.append(a)
        boxes = out
    return [tuple(int(v) for v in b) for b in boxes]


def split_paragraphs(text_bw, box, th):
    """Split one text block into paragraphs.

    The block is cut into lines with a horizontal projection profile (rows
    that contain ink). A new paragraph starts before a line when
      * the gap above it is clearly larger than the normal line gap, or
      * the previous line ends early (last line of a paragraph / a heading), or
      * the line is indented (first line of a paragraph).
    """
    x, y, w, h = box
    sub = text_bw[y:y + h, x:x + w] > 0
    rows = sub.any(1)
    lines, start = [], None
    for i, r in enumerate(np.append(rows, False)):
        if r and start is None:
            start = i
        elif not r and start is not None:
            if i - start >= 2:
                lines.append([start, i])
            start = None
    if len(lines) <= 1:
        return [box]
    ext = []
    for a, b in lines:
        cols = np.nonzero(sub[a:b].any(0))[0]
        ext.append((cols.min(), cols.max()))
    gaps = [lines[i][0] - lines[i - 1][1] for i in range(1, len(lines))]
    med_gap = float(np.median(gaps))
    right = max(e[1] for e in ext)
    left = min(e[0] for e in ext)
    paras, cur = [], [0]
    for i in range(1, len(lines)):
        big_gap = gaps[i - 1] > med_gap + 0.6 * th
        prev_short = ext[i - 1][1] < right - 4 * th
        indented = ext[i][0] > left + 1.2 * th and ext[i - 1][0] <= left + 0.5 * th
        if big_gap or prev_short or indented:
            paras.append(cur)
            cur = []
        cur.append(i)
    paras.append(cur)
    out = []
    for p in paras:
        a, b = lines[p[0]][0], lines[p[-1]][1]
        cols = np.nonzero(sub[a:b].any(0))[0]
        out.append((int(x + cols.min()), int(y + a), int(cols.max() - cols.min() + 1), int(b - a)))
    return out


def analyze_layout(gray, min_area_frac=0.0015, kx_mult=1.5, ky_mult=1.1, split=True):
    """Two-stage layout analysis. Returns (regions, binary image).

    Stage 1 - FIGURES: connected components much bigger than a letter
      (taller than 3x the letter height, or long ruled lines) are graphic
      "seeds". Seeds close to each other are grouped with a dilation, and the
      figure box is the tight box around all ink in that group (so axis
      labels and captions inside a chart stay with the chart).
    Stage 2 - TEXT: everything outside figures is letter-sized. A
      rectangular dilation (wider than tall) joins letters into words, words
      into lines and lines into paragraphs; each blob is one text region.
    """
    bw = binarize_page(gray)
    H, W = bw.shape
    th = estimate_text_height(bw)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    hgt, wid = st[:, cv2.CC_STAT_HEIGHT], st[:, cv2.CC_STAT_WIDTH]
    seed_ids = np.nonzero((hgt > 3.0 * th) | (wid > 12 * th))[0]
    seed_ids = seed_ids[seed_ids > 0]
    seeds = np.isin(lab, seed_ids).astype(np.uint8) * 255

    regions = []
    figure_mask = np.zeros_like(bw)
    # --- tables: >= 2 thin horizontal rules with the same left/right ends
    rule_ids = [i for i in seed_ids if hgt[i] <= max(3, 0.5 * th) and wid[i] > 12 * th]
    rules = sorted([tuple(st[i, :4]) for i in rule_ids], key=lambda r: r[1])
    table_boxes, used = [], set()
    for a in range(len(rules)):
        if a in used:
            continue
        grp = [rules[a]]
        for b in range(a + 1, len(rules)):
            if b in used:
                continue
            r0, r1 = grp[-1], rules[b]
            same_span = abs(r0[0] - r1[0]) < 3 * th and abs(r0[0] + r0[2] - r1[0] - r1[2]) < 3 * th
            if same_span and r1[1] - r0[1] < 100 * th:
                grp.append(r1)
                used.add(b)
        if len(grp) >= 2:
            used.add(a)
            x0 = min(r[0] for r in grp)
            x1 = max(r[0] + r[2] for r in grp)
            y0, y1 = grp[0][1], grp[-1][1] + grp[-1][3]
            table_boxes.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
    for b in table_boxes:
        x, y, w, h = b
        figure_mask[y:y + h, x:x + w] = 255
        regions.append(dict(box=b, label="figure", kind="table",
                            features=region_features(bw[y:y + h, x:x + w], th)))
    in_table = np.isin(lab, rule_ids)
    seeds[in_table] = 0
    seed_ids = np.array([i for i in seed_ids if i not in set(rule_ids)
                         or not any(b[1] <= st[i, 1] <= b[1] + b[3] for b in table_boxes)], int)
    seeds = np.isin(lab, seed_ids).astype(np.uint8) * 255
    seeds[figure_mask > 0] = 0
    if len(seed_ids):
        k = max(3, int(2.5 * th))
        grouped = cv2.dilate(seeds, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        gn, glab, gst, _ = cv2.connectedComponentsWithStats(grouped, 8)
        fboxes = []
        for i in range(1, gn):
            x, y, w, h, _ = gst[i]
            ys, xs = np.nonzero((glab[y:y + h, x:x + w] == i) & (bw[y:y + h, x:x + w] > 0))
            if len(xs) == 0:
                continue
            bx, by = x + xs.min(), y + ys.min()
            bw_, bh_ = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            if bw_ * bh_ >= min_area_frac * H * W:
                fboxes.append((bx, by, bw_, bh_))
        for b in _merge_boxes(fboxes, gap=int(2 * th)):
            x, y, w, h = b
            figure_mask[y:y + h, x:x + w] = 255
            regions.append(dict(box=b, label="figure",
                                features=region_features(bw[y:y + h, x:x + w], th)))

    text_bw = cv2.bitwise_and(bw, cv2.bitwise_not(figure_mask))
    text_bw[np.isin(lab, seed_ids)] = 0          # stray seeds outside figures
    kx, ky = max(3, int(th * kx_mult)), max(3, int(th * ky_mult))
    blocks = cv2.dilate(text_bw, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)))
    tn, _, tst, _ = cv2.connectedComponentsWithStats(blocks, 8)
    for i in range(1, tn):
        x, y, w, h, _ = tst[i]
        # remove the dilation margin -> tight box around the ink
        sub = text_bw[y:y + h, x:x + w]
        ys, xs = np.nonzero(sub)
        if len(xs) == 0:
            continue
        b = (int(x + xs.min()), int(y + ys.min()), int(xs.max() - xs.min() + 1),
             int(ys.max() - ys.min() + 1))
        if b[2] * b[3] < min_area_frac * H * W * 0.5:
            continue
        for pb in (split_paragraphs(text_bw, b, th) if split else [b]):
            regions.append(dict(box=pb, label="text",
                                features=region_features(bw[pb[1]:pb[1] + pb[3], pb[0]:pb[0] + pb[2]], th)))
    regions = _absorb_labels(regions, th, bw)
    return regions, bw


def _absorb_labels(regions, th, bw):
    """Short text pieces touching a figure (axis labels, legends, panel
    letters) belong to that figure, not to the body text."""
    figs = [r for r in regions if r["label"] == "figure" and r.get("kind") != "table"]
    others = [r for r in regions if r not in figs]
    changed = True
    while changed and figs:
        changed = False
        keep = []
        for r in others:
            x, y, w, h = r["box"]
            short = r["label"] == "text" and h < 3.2 * th
            hit = None
            for f in figs:
                fx, fy, fw, fh = f["box"]
                m = 1.5 * th
                if (x < fx + fw + m and fx - m < x + w and y < fy + fh + m and fy - m < y + h
                        and w < 0.9 * fw):
                    hit = f
                    break
            if short and hit is not None:
                fx, fy, fw, fh = hit["box"]
                x0, y0 = min(x, fx), min(y, fy)
                x1, y1 = max(x + w, fx + fw), max(y + h, fy + fh)
                hit["box"] = (x0, y0, x1 - x0, y1 - y0)
                changed = True
            else:
                keep.append(r)
        others = keep
    for f in figs:
        x, y, w, h = f["box"]
        f["features"] = region_features(bw[y:y + h, x:x + w], th)
    return figs + others


def draw_regions(img, regions):
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    colors = {"text": (200, 120, 30), "figure": (40, 90, 220), "drawing": (40, 90, 220),
              "measurement": (40, 160, 40), "label": (150, 150, 150)}
    for r in regions:
        x, y, w, h = r["box"]
        c = colors.get(r["label"], (0, 0, 0))
        overlay = out.copy()
        cv2.rectangle(overlay, (x, y), (x + w, y + h), c, -1)
        out = cv2.addWeighted(overlay, 0.15, out, 0.85, 0)
        cv2.rectangle(out, (x, y), (x + w, y + h), c, 2)
        cv2.putText(out, r.get("name", r["label"]), (x + 4, max(y - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2, cv2.LINE_AA)
    return out


# =====================================================================
# Part B: design sheet
# =====================================================================
def order_corners(pts):
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])


def find_page(img):
    """Locate the sheet of paper in a photo.

    The template has 4 black square markers in its corners; we look for them
    first (robust even if the paper edge is not visible). If they are not
    found we fall back to the largest 4-sided contour (the paper edge).
    Returns the 4 corner points or None.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    H, W = gray.shape
    # local (adaptive) threshold: a shadow over one corner must not hide a marker
    block = (max(H, W) // 15) | 1
    dark = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (5, 5), 0), 255,
                                 cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 25)
    # RETR_LIST: the markers sit *inside* the dark table area around the paper,
    # so we need nested contours too, not only the outermost ones
    cnts, _ = cv2.findContours(dark, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    squares = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 1e-4 * H * W or a > 0.01 * H * W:
            continue
        x, y, w, h = cv2.boundingRect(c)
        hull = cv2.convexHull(c)
        solidity = a / max(cv2.contourArea(hull), 1)
        if 0.7 < w / h < 1.4 and solidity > 0.9 and a / (w * h) > 0.8:
            squares.append((a, x + w / 2, y + h / 2))
    if len(squares) >= 4:
        # the 4 markers are the squares closest to the 4 image corners
        pts = np.array([[cx, cy] for _, cx, cy in squares])
        corners = []
        for tx, ty in [(0, 0), (W, 0), (W, H), (0, H)]:
            corners.append(pts[np.argmin((pts[:, 0] - tx) ** 2 + (pts[:, 1] - ty) ** 2)])
        quad = order_corners(np.array(corners))
        if len({tuple(p) for p in quad}) == 4 and cv2.contourArea(quad) > 0.2 * H * W:
            return quad, "markers"
    # fallback: paper edge
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.contourArea(approx) > 0.2 * H * W:
            return order_corners(approx), "paper-edge"
    return None, "none"


# marker centres on the template (pixels at 150 dpi) - see make_template.py
MARKER_INSET = 50


def warp_sheet(img):
    """Perspective-correct the photo into a flat A4 image (1240x1754)."""
    corners, how = find_page(img)
    if corners is None:
        return cv2.resize(img, (SHEET_W, SHEET_H)), None, "none"
    if how == "markers":
        m = MARKER_INSET
        dst = np.float32([[m, m], [SHEET_W - m, m], [SHEET_W - m, SHEET_H - m], [m, SHEET_H - m]])
    else:
        dst = np.float32([[0, 0], [SHEET_W, 0], [SHEET_W, SHEET_H], [0, SHEET_H]])
    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(img, M, (SHEET_W, SHEET_H), borderValue=(255, 255, 255)), corners, how


def detect_ruled_boxes(bw):
    """Find printed boxes (table cells, drawing frame) via line morphology.

    Opening with a long thin horizontal kernel keeps only horizontal lines;
    same with a vertical kernel. Their union is the printed grid, and every
    enclosed white area of the grid is a box.
    """
    H, W = bw.shape
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (W // 25, 1)))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, H // 35)))
    grid = cv2.dilate(cv2.bitwise_or(horiz, vert), np.ones((3, 3), np.uint8))
    cnts, hier = cv2.findContours(grid, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    if hier is None:
        return boxes, grid
    for c, h in zip(cnts, hier[0]):
        if h[3] == -1:          # we want the holes (inner contours) = box interiors
            continue
        x, y, w, hh = cv2.boundingRect(c)
        if w > 40 and hh > 30:
            boxes.append((x, y, w, hh))
    return boxes, grid


def understand_sheet(sheet_bgr):
    """Layout of a warped design sheet -> drawing box + measurement cells + text."""
    gray = cv2.cvtColor(sheet_bgr, cv2.COLOR_BGR2GRAY)
    bw = binarize_page(gray)
    boxes, grid = detect_ruled_boxes(bw)
    if not boxes:
        return None
    # the drawing frame = the biggest box
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    drawing = boxes[0]
    dx, dy, dw, dh = drawing
    # table cells = remaining boxes outside the drawing frame, similar height
    cells = [b for b in boxes[1:] if b[0] > dx + dw - 5 or b[0] + b[2] < dx + 5]
    rows = {}
    for b in cells:
        key = int(round((b[1] + b[3] / 2) / 20))
        rows.setdefault(key, []).append(b)
    table = []
    for key in sorted(rows):
        r = sorted(rows[key], key=lambda b: b[0])
        if len(r) >= 2:
            table.append({"label_cell": r[0], "value_cell": r[-1]})
    # assign each value cell to a field by its vertical position: after the
    # perspective warp the sheet is in template coordinates, so row k is
    # centred at TABLE_Y0 + HEADER_H + (k + 0.5) * ROW_H. This is robust even
    # if one row line was not detected.
    measurement_cells = {}
    for row in table:
        x, y, w, h = row["value_cell"]
        k = int(round((y + h / 2 - TABLE_Y0 - HEADER_H) / ROW_H - 0.5))
        if 0 <= k < len(FIELDS) and h < 1.6 * ROW_H:
            measurement_cells[FIELDS[k]] = row["value_cell"]

    # everything outside boxes -> generic layout analysis (printed text)
    masked = gray.copy()
    for b in boxes:
        x, y, w, h = b
        masked[max(0, y - 14):y + h + 14, max(0, x - 14):x + w + 14] = 255
    masked[cv2.dilate(grid, np.ones((15, 15), np.uint8)) > 0] = 255
    text_regions, _ = analyze_layout(masked, min_area_frac=0.0004)
    H, W = gray.shape
    for r in text_regions:
        x, y, w, h = r["box"]
        cx, cy = x + w / 2, y + h / 2
        near_corner = min(cx, W - cx) < 110 and min(cy, H - cy) < 110
        if r["label"] == "figure" and near_corner and 0.6 < w / max(h, 1) < 1.6:
            r["label"], r["name"] = "label", "marker"
        elif r["label"] == "figure" and h < 70 and w > 3 * h:
            r["label"], r["name"] = "label", "form line"
        elif r["label"] == "figure" and h < 60 and w < 120:
            r["label"] = "text"      # large heading letters, not a picture
    def sliver(r):
        # thin leftovers of the printed frame/table borders (not real content)
        w, h = r["box"][2], r["box"][3]
        return min(w, h) < 60 and max(w, h) > 8 * min(w, h)

    known = [drawing] + list(measurement_cells.values())

    def covered(r):
        # leftovers of the drawing frame / table that are already understood
        x, y, w, h = r["box"]
        inter = 0
        for bx, by, bw_, bh in known:
            ix = max(0, min(x + w, bx + bw_ + 20) - max(x, bx - 20))
            iy = max(0, min(y + h, by + bh + 20) - max(y, by - 20))
            inter += ix * iy
        return inter > 0.3 * w * h

    text_regions = [r for r in text_regions if r["box"][3] > 8
                    and not (r["label"] == "figure" and (sliver(r) or covered(r)))]
    return dict(drawing=drawing, cells=measurement_cells, table_rows=table,
                text_regions=text_regions, grid=grid, bw=bw)


def extract_garment(sheet_gray, drawing_box, pad=12):
    """Garment silhouette from the drawing frame.

    binarize -> close small gaps in the pencil line -> fill holes ->
    keep the largest shape -> outline polygon.
    """
    x, y, w, h = drawing_box
    crop = sheet_gray[y + pad:y + h - pad, x + pad:x + w - pad]
    bw = binarize_page(crop)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    mask = np.zeros_like(bw)
    cv2.drawContours(mask, [c], -1, 255, -1)          # filled silhouette (holes filled)
    poly = cv2.approxPolyDP(c, 0.004 * cv2.arcLength(c, True), True)
    gx, gy, gw, gh = cv2.boundingRect(c)
    # vertical symmetry axis from the centre of mass (front piece is cut on fold)
    m = cv2.moments(mask, True)
    axis_x = m["m10"] / m["m00"]
    left = mask[:, :int(round(axis_x))]
    right = cv2.flip(mask[:, int(round(axis_x)):], 1)
    k = min(left.shape[1], right.shape[1])
    a, b = left[:, -k:] > 0, right[:, -k:] > 0
    symmetry = (a & b).sum() / max((a | b).sum(), 1)
    return dict(contour=c + [x + pad, y + pad], poly=poly + [x + pad, y + pad], mask=mask,
                offset=(x + pad, y + pad), bbox=(gx, gy, gw, gh), axis_x=axis_x,
                symmetry=float(symmetry))


def half_piece_svg(garment, length_cm=None, seam_cm=1.0):
    """Build an SVG 'cut on fold' half piece (draft) with seam allowance.

    Scale: if the Length measurement was read (Idea 2), pixels are converted
    to centimetres using sketch height = garment length.
    """
    mask = garment["mask"]
    gx, gy, gw, gh = garment["bbox"]
    ax = int(round(garment["axis_x"]))
    half = mask[:, :ax].copy()
    cm_per_px = (length_cm / gh) if length_cm else None
    seam_px = int(round(seam_cm / cm_per_px)) if cm_per_px else 8
    seam = cv2.dilate(half, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * seam_px + 1,) * 2))
    seam[:, ax - 1:] = 0          # no seam allowance on the fold line

    def path(m):
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            return ""
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2)
        return "M " + " L ".join(f"{p[0]},{p[1]}" for p in c) + " Z"

    ys, xs = np.nonzero(seam | half)
    pad = 20
    vx, vy = int(xs.min()) - pad, int(ys.min()) - pad
    vw, vh = (ax + 70) - vx, int(ys.max()) + pad - vy
    unit = cm_per_px if cm_per_px else 1
    lines = ["FRONT", "Cut 1 on fold"]
    if cm_per_px:
        lines += [f"Length {length_cm:g} cm", f"Seam allowance {seam_cm:g} cm", "(draft from sketch)"]
    else:
        lines += ["No scale (Length not read)"]
    tx, ty = ax - 150, gy + gh * 0.45      # inside the piece, next to the fold
    text = "".join(f'<text x="{tx:.0f}" y="{ty + i * 24:.0f}" font-size="{20 if i == 0 else 14}" '
                   f'font-family="Arial" font-weight="{"bold" if i == 0 else "normal"}" fill="#333">{t}</text>'
                   for i, t in enumerate(lines))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{vw * unit:.1f}{'cm' if cm_per_px else ''}" height="{vh * unit:.1f}{'cm' if cm_per_px else ''}" viewBox="{vx} {vy} {vw} {vh}">
  <path d="{path(seam)}" fill="none" stroke="#888" stroke-dasharray="6,4" stroke-width="2"/>
  <path d="{path(half)}" fill="#f3efe6" stroke="#222" stroke-width="2.5"/>
  <line x1="{ax}" y1="{gy}" x2="{ax}" y2="{gy + gh}" stroke="#c8553d" stroke-width="3" stroke-dasharray="14,6"/>
  <text x="{ax + 30}" y="{gy + gh / 2}" font-size="18" font-family="Arial" fill="#c8553d" transform="rotate(90 {ax + 30} {gy + gh / 2})" text-anchor="middle">PLACE ON FOLD</text>
  {text}
</svg>"""
    return svg, half, seam, cm_per_px
