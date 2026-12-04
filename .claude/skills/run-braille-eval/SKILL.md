---
name: run-braille-eval
description: Score BrailleX models and turn the scores into charts. Use this whenever someone asks how good a reader or translator is, wants to compare models such as lookup vs transformer, needs numbers or graphs for the video or README, wants results or plots refreshed, sees a surprising number, or wants to check the demo before recording or pushing.
---

# Run an eval and refresh the charts

The numbers and charts are what this project is judged on, so they have to be real and
reproducible: one command per number, every run logged, nothing edited by hand.

## Steps

1. **See what exists.** `ls data/test/` lists the test sets. `python evaluate.py --help` lists the
   model names, which come from the registry.
2. **Pick a stage the test set supports.** A stage needs both of its fields in the JSONL:

   | Stage | Model reads | Scored against | Test sets |
   |---|---|---|---|
   | `translate` | `braille` | `latex` | `sample`, `clean`, `noise_*` |
   | `vision` | `image` | `braille` | `clean`, `faint_dots`, `ghost_dots`, `misaligned`, `real` |
   | `e2e` | `image` | `latex` | the synthetic image sets (not `real`, it has no LaTeX) |

3. **Run it.** One command per model and test set, for example
   `python evaluate.py --stage translate --model lookup --test clean`.
   For e2e, join the names: `--model yolo+transformer`. Each run prints n, cer and exact, and
   appends a row to `results/results.csv`.
4. **Check the number** against the list below before believing it.
5. **Redraw.** `python plots.py` rebuilds `results/*.png` from the latest row per stage, model and
   test set.
6. **Report** a small table: stage, model, test set, n, character accuracy (1 - cer), exact match.
   Say which rows are new, and mention anything the checks below turned up.

## Reading the numbers

- **Vision exact match near 0 is normal.** One wrong cell fails a whole page. Read character
  accuracy for vision.
- **Translate scores are identical on `clean`, `faint_dots`, `ghost_dots` and `misaligned`.** That
  is expected: the translate stage is fed the true braille, so physical page errors never reach
  it. Compare translators on `clean` and `noise_*`, or run e2e.
- **A trained model at or near 100%.** Suspect leakage first. Check that no test LaTeX appears in
  `data/train/`.
- **The lookup baseline beats the transformer.** That can be true early on. Report it as it is.
- **Exact match is strict about LaTeX style** (`x^2` is not `x^{2}`). If a model loses on style
  alone, say so. Do not quietly loosen the metric.
- **A missing image file** means the test images are not on this machine. They are not in git:
  regenerate or download them (see AGENTS.md).

## Rules that keep the results honest

- Never edit a test set, a prediction or `results.csv` to improve a number. If a test set is
  wrong, fix it, say so, and rerun every model on it so the rows stay comparable.
- Made-up numbers never go into `results.csv` or the real chart files. `python plots.py --demo`
  is for checking layout. It writes `results/demo_*.png` with "DEMO DATA" in the title.
- `sample` is a smoke test. It is not charted and not quoted as a result.

## Before recording the demo or pushing

Run these and fix anything that fails:

```
python -m unittest
python evaluate.py --stage translate --model lookup --test sample   # expect exact = 0.80
python plots.py
streamlit run app.py     # upload a photo, switch models in the dropdown
git status               # no weights, datasets or demo_ charts staged
```

The lookup baseline scores 8 of 10 on `sample` by design: the fraction row and the power row need
structure it does not have. A different score means the baseline or the sample file changed.
