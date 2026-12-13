# ✂️ Design Sheet Reader: Computer Vision for an AI Sewing-Pattern Generator

**BSCS 4388 Computer Vision, Final Project (Fall 2026)** · Instructor: Dr. Anas Al-Tirawi
**Team:** Ruba Barowis (2220047) · _Ghofran Tamboosi (2310506)_

**Topic:** Document Analysis and Recognition. We implemented **two sub-ideas** from the course list:

| | Course sub-idea | What it does in our system |
|---|---|---|
| **Idea 1** | *Document layout analysis for information extraction and document understanding* | Finds the design sheet in a phone photo, straightens it, separates the **garment drawing**, the **measurement table** and the **printed text**, then extracts the **garment outline** |
| **Idea 2** | *Handwritten digit recognition for automated data entry* | A CNN trained on **MNIST** reads the **handwritten body measurements** (e.g. `88`, `70.5`) so nobody has to type them |

### Why this project: our capstone
Our capstone is an **AI website that turns a fashion designer's sketch + measurements into a
print-ready sewing pattern**. Designers usually work on paper. This project is the
**computer-vision front end** of the capstone: the designer takes a photo of a paper
design sheet, and the system turns it into structured data (measurements in cm +
garment outline in cm) that the pattern generator can use.

![before and after](results/screenshots/before_after_sheet_002.png)

---

## Results

| What was tested | Data | Result |
|---|---|---|
| Idea 2: digit CNN | MNIST test set, 10,000 images | **99.58 % accuracy** (42 errors) |
| Idea 1: layout analysis | PubLayNet, 20 annotated pages, 193 regions | **99.4 %** of detected regions classified correctly (text vs figure) · **79.8 %** of regions found (IoU ≥ 0.5) · pixel F1: text **0.92**, figure **0.70** |
| Idea 1 on design sheets | 60 unseen phone-photo sheets | page found **60/60** · all 6 measurement boxes found **60/60** |
| **Whole system** (Idea 1 + Idea 2) | 60 unseen phone-photo sheets, 300 handwritten measurements | **95.7 %** (287/300) of measurements read exactly right · empty boxes correct **60/60** |

Result files: `results/digits_metrics.json`, `results/layout_metrics.json`,
`results/end_to_end_metrics_samples_test.json` and the plots in `results/`.

---

## How it works

```
 phone photo ──► [Idea 1] find 4 corner markers ──► perspective warp (flat A4)
                        │
                        ├─► line morphology ──► drawing frame + measurement table cells
                        ├─► two-stage layout analysis ──► text / figure regions
                        └─► contour of the sketch ──► garment silhouette + symmetry axis
                                                     │
 measurement cells ──► [Idea 2] binarize ──► split characters ──► MNIST-style 28×28
                                         ──► CNN ──► "70.5" + confidence
                                                     │
            Length (Idea 2) ÷ sketch height (Idea 1) = cm per pixel
                                                     ▼
           JSON (measurements + outline in cm) + draft "cut on fold" half piece (SVG)
```

### Idea 1: Layout analysis (`src/layout.py`)
1. **Page detection**: adaptive threshold → contours → the 4 black corner squares of the
   template (fallback: the largest 4-sided contour = paper edge).
2. **Perspective correction**: `cv2.getPerspectiveTransform` + `warpPerspective` → a flat
   1240×1754 (A4 at 150 dpi) image.
3. **Table and frame detection**: morphological *opening* with long horizontal and vertical
   kernels keeps only ruled lines; the holes of that grid are the boxes. The largest box is
   the drawing frame; the boxes in the table are measurement cells, matched to fields by
   their row position.
4. **Generic layout analysis** (also evaluated on PubLayNet):
   * *Figures*: components much bigger than a letter (taller than 3× text height, or
     long rules) are graphic seeds; seeds are grouped by dilation; tables are found from
     stacked horizontal rules; small labels touching a figure are absorbed into it.
   * *Text*: letter-sized components are joined by a wide dilation into blocks, and each
     block is split into paragraphs using a projection profile (indent, short last line,
     bigger gap).
5. **Garment extraction**: binarize the frame → morphological closing → largest external
   contour → filled silhouette, polygon, symmetry axis (centre of mass) and symmetry score.

### Idea 2: Handwritten digit recognition (`src/digits.py`, `train_digits.py`)
* **CNN**: 4 conv layers (32-32-64-64, BatchNorm, max-pooling), dropout, 2 fully connected
  layers; Adam + OneCycle learning rate; **data augmentation** (random rotation ±12°,
  scale, shift) so it copes with real handwriting; 4 epochs on CPU (5 to 10 minutes).
* **From box to number**: Otsu threshold → connected components (left to right) → merge
  broken strokes, drop specks, detect the decimal point → each digit is normalised **exactly
  like MNIST** (20×20 box, centred by centre of mass in 28×28, stroke thickness matched) →
  CNN.
* **Safety checks**: a reading is flagged *"please check"* if the CNN confidence is < 0.80,
  if it is not a valid number, or if it is outside a realistic range (e.g. hip 60 to 170 cm).

---

## Run it

```bash
git clone https://github.com/ruba576432-blip/design-sheet-reader.git
cd design-sheet-reader
pip install -r requirements.txt
python download_data.py       # only needed if data/ is empty (MNIST + PubLayNet pages)

python app.py                 # live demo at http://127.0.0.1:7860 (upload or webcam)
python server.py              # website prototype "Sketch2Pattern" at http://127.0.0.1:8000
python demo.py samples_test/sheet_002.jpg   # command-line demo -> outputs/
```

Reproduce every number:

```bash
python train_digits.py --epochs 4                 # Idea 2: train + MNIST test (5-10 min CPU)
python eval_layout.py                             # Idea 1: PubLayNet evaluation
python make_sample_sheets.py --n 60 --seed 2026 --out samples_test
python eval_end_to_end.py --dir samples_test      # whole system
python make_screenshots.py                        # before/after images
```

**Your own sheet:** print `template/design_sheet_template.pdf`, draw the front view of a
garment in the frame with a dark pen, write the measurements in the table, take a photo
with all 4 corner squares visible, and upload it to the app.

## Repository structure

```
src/layout.py            Idea 1: page detection, warp, table/frame, layout analysis, garment outline
src/digits.py            Idea 2: CNN model, MNIST-style preprocessing, multi-digit reader
src/pipeline.py          joins Idea 1 + Idea 2, sanity checks, JSON + annotated image
download_data.py         downloads MNIST + PubLayNet example pages into data/
train_digits.py          trains/evaluates the CNN on MNIST
eval_layout.py           evaluates layout analysis on PubLayNet
eval_end_to_end.py       evaluates the whole system on photographed sheets
make_template.py         printable design-sheet template (PNG + PDF)
make_sample_sheets.py    builds photographed test sheets with ground truth
app.py / demo.py         live web demo / command-line demo
server.py + website/     website prototype of the capstone front end (FastAPI + one HTML page)
models/digit_cnn.pt      trained weights
data/                    MNIST + PubLayNet example pages (see DATASETS.md)
samples/, samples_test/  dev and final test sheets
results/                 metrics, plots, before/after screenshots
notebooks/run_in_colab.ipynb  runs the whole project in Google Colab
```

## Limitations and next steps
* The test photos are realistic simulations (perspective, lighting, blur, noise) with real
  MNIST handwriting. Real phone photos of real handwriting are the next test.
* The CNN reads digits only; field names come from the template rows (no OCR of words).
* On PubLayNet, *lists* and *tables without ruled lines* are not separated well (0/7, 2/6).
  A learned detector (e.g. Faster R-CNN trained on PubLayNet) would fix this.
* The half piece is a **draft silhouette** from the sketch, not a finished pattern. Darts,
  ease and grading are the job of the capstone's pattern generator.

## References
* Y. LeCun et al., *Gradient-based learning applied to document recognition*, Proc. IEEE, 1998 (MNIST, LeNet).
* X. Zhong, J. Tang, A. Jimeno Yepes, *PubLayNet: largest dataset ever for document layout analysis*, ICDAR 2019.
* N. Otsu, *A threshold selection method from gray-level histograms*, IEEE TSMC, 1979.
* K. Y. Wong, R. G. Casey, F. M. Wahl, *Document analysis system* (run-length smoothing), IBM J. R&D, 1982.
* OpenCV documentation: https://docs.opencv.org · PyTorch: https://pytorch.org · Gradio: https://gradio.app
* Development was assisted by an AI tool (Claude) for guidance and code drafting, as the course
  plagiarism statement allows; all parts were reviewed, run and understood by the team.