# BrailleX: models and data (for the pipeline)

What the data/model side provides, and how to call it.

## Stage 1: photo to braille cells

- Weights: `models/stage1/synthonly_r1_clean.pt` (YOLOv8 nano, about 6 MB). It was trained **only on synthetic pages**, starting from COCO weights. Real data (Angelina, DSBI) is used only for testing.
  - It reads 95% of cells correctly on held-out synthetic math pages, but only 12% on real Angelina photos and 10% on real DSBI scans. That gap is the honest MVP result.
  - Rounds 2 and 3 (`synthonly_r2_flat.pt`, `synthonly_r3_flat_faint.pt`) handle synthetic flat lighting and faint dots better, but they do worse on real images.
  - `models/stage1/angelina_trained/` holds comparison models that saw Angelina in training. See `results/angelina_trained/README.md`. Don't present them as the main result.
- Run it with:
  ```python
  from ultralytics import YOLO
  model = YOLO("models/stage1/synthonly_r1_clean.pt")
  res = model.predict(image, imgsz=1024, conf=0.25, max_det=1500)[0]
  ```
  - `max_det=1500` matters: a page can have 600+ cells and the default of 300 silently drops the rest.
- Output per detected cell:
  - box: `res.boxes.xyxy`
  - confidence: `res.boxes.conf`
  - class: `res.boxes.cls`, an integer from 0 to 62
- **Class to braille:** `mask = class + 1` (dot 1 = bit 0 ... dot 6 = bit 5). Unicode character = `chr(0x2800 + mask)`.
  - Example: class 0 → mask 1 → ⠁ (dot 1).
  - The blank cell (U+2800) is never detected. Line grouping inserts it for gaps.

## Bridge: line grouping (pipeline side)

- Group boxes into rows by y, sort each row by x, and insert `⠀` (U+2800) where the horizontal gap is wider than about 1.5 cell pitches.
- Stage 2 expects **one line per call**. Its training data puts single blank cells around `=`, `<` and `>` (for example `⠼⠉⠐⠖⠼⠙⠀⠐⠶⠀⠼⠛`).
- Synthetic pages separate expressions on the same line with 3 blank cells.
- Ground truth for testing grouping: every synthetic page has `pages/<split>/<page>.json`, which lists each line's exact braille string and its LaTeX expressions.

## Stage 2: braille to LaTeX

- Weights: `models/stage2/translator_noise.pt`. This one was trained with simulated Stage 1 errors; use it in the app. A clean-trained model is also kept for comparison.
- Run it with:
  ```python
  from stage2.model import Translator
  t = Translator.load("models/stage2/translator_noise.pt")
  t.translate("⠼⠉⠐⠖⠼⠙")            # "3 + 4"
  t.translate([line1, line2])       # batch
  ```
- It needs only `torch`. No SymPy or MathCAT at runtime.
- Output is LaTeX, ready for `st.latex(...)`.
- Limits:
  - single-line school math only (UEB)
  - it was trained on expressions up to 27 cells, so split longer lines on the 3-blank-cell separator first

## Data on the Lexar drive (`/Volumes/Lexar/BrailleX Data`)

| Path | Contents |
|---|---|
| `stage1/angelina_yolo/` | Angelina photos in YOLO format (real test data: 284 braille photos + 44 non-braille). Folder splits follow Angelina's own lists |
| `stage1/dsbi_yolo/` | DSBI scans in YOLO format (real test data: 110 double-sided pages, 45,627 cells) |
| `stage1/synthetic/images/train`, `val` | Clean synthetic UEB math pages (300 / 50) |
| `stage1/synthetic/images/test_<condition>` | The same 60 pages under each condition: clean, faint, erased, ghost, misaligned, flat_light |
| `stage1/synthetic/pages/` | Per-page ground-truth braille lines + LaTeX |
| `stage2/ueb_pairs.jsonl` | 10,000 braille/LaTeX pairs (train 8,000 / val 1,000 / test 1,000) |
| `models/` | Trained weights (copied after training) |

The `path:` inside the YOLO `.yaml` files points to the original folder. Edit it if you train from the drive.
