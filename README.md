# BrailleX

Turn a photo of a blind student's braille math into LaTeX, so a sighted teacher can mark it the same day.

```
photo --[Stage 1: vision]--> Unicode braille --[Stage 2: translation]--> LaTeX
```

## Why two stages with fixed contracts

Each stage has one input and one output type, so any model can be swapped in and scored by the same
`evaluate.py`. Example: the lookup-table baseline and the transformer are both `Translator`s, so
comparing them is just `--model lookup` vs `--model transformer`.

| Piece | Stack | Why |
|---|---|---|
| Vision data | Angelina dataset + OpenCV synthetic pages | Real photos for testing, synthetic for controlled error types |
| Vision model | Ultralytics YOLO nano (fine-tuned) on Vast.ai | Whole-cell detection works (Angelina paper), nano trains fast and cheap |
| Translation data | SymPy -> MathML -> MathCAT -> UEB braille | Unlimited labelled pairs without hand-transcribing |
| Translation model | Small PyTorch `nn.Transformer` | Braille math is context dependent, a seq2seq model can learn that |
| Baseline | Lookup table with a number-mode flag | Proves swappability, gives a floor to beat |
| Eval + graphs | Python, rapidfuzz, Matplotlib | Char error rate + exact match, one CSV, one plot script |
| Demo | Streamlit | Upload a photo, pick models from a dropdown |

## Quick start

```
pip install -r requirements.txt            # infra + lookup baseline
pip install -r requirements-models.txt     # only for the YOLO reader and the transformer
python -m unittest
python evaluate.py --stage translate --model lookup --test sample
python plots.py
streamlit run app.py
```

## What the numbers mean

- Vision is scored by character accuracy, translation by exact match of the whole expression.
- The real photos are text braille, not math, so they test the vision stage only. End-to-end
  numbers come from synthetic pages.
- The test sets are frozen. Nobody trains on them.

## MVP vs later

MVP: UEB, synthetic error-type test sets + real photo test set, lookup vs transformer, one app.
Later: Nemeth, confidence scores flagged to teacher, DSBI double-sided pages, Blender 3D synthetic
pages, student-error copies, Im2latex formulas, comparing LaTeX by meaning instead of by string.

## Working with coding agents

`AGENTS.md` holds the contracts and rules every agent reads first. `.claude/skills/` holds the
three procedures we repeat: checking braille cells, plugging in a model, and running an eval.

## Team

Caden: infra (interfaces, eval, plots, app). Mark: models + data.
