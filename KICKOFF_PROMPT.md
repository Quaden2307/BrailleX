Read AGENTS.md first, then the three skills in .claude/skills/ (they are in skills/ at the repo
root if I haven't moved them yet). I'm Caden and I own the infra side of BrailleX. Build my part of
the MVP so it runs end to end today without waiting on Mark's models. Keep it small: plain
functions, nothing beyond requirements.txt.

If this folder is not a git repo yet, run `git init` and commit the scaffold first, so your work
shows up as a diff.

Already in place, don't rewrite: braille.py (cell helpers and the UEB table), models/base.py,
models/__init__.py, data/test/sample.jsonl (10 checked rows), test_basics.py.

Build in this order. Run each step before moving on.

1. `metrics.py`: implement the four functions as their docstrings say. Add tests to test_basics.py.

2. `models/lookup_translator.py`: the baseline, as its docstring says. Use the ueb-braille-cells
   skill and build the table from braille.SIGNS, LETTERS and DIGITS. Never type braille glyphs.
   Add a test that runs it over sample.jsonl.

3. `evaluate.py`: argparse with `--stage {translate,vision,e2e}`, `--model`, `--test`. Which fields
   each stage reads and scores is in AGENTS.md. For e2e, `--model` is `reader+translator`.
   Normalize both sides, print n, cer and exact, and append a row to results/results.csv (create it
   with a header if missing). Exit with a one-line message instead of a traceback when: the model
   name is unknown, the test set has no rows with the fields the stage needs, an image file is
   missing, or the model raises NotImplementedError or FileNotFoundError ("model not ready yet").
   Check: `python evaluate.py --stage translate --model lookup --test sample` prints exact = 0.80.
   The fraction row and the power row fail by design.

4. `plots.py`: read results.csv, keep the latest row per (stage, model, test_set), skip the test
   set named "sample". Write two grouped bar charts with Matplotlib:
   - results/vision_by_error_type.png: vision stage. x = test set in the order clean, faint_dots,
     ghost_dots, misaligned, real. y = character accuracy (1 - cer, floored at 0). One bar per reader.
   - results/translator_comparison.png: translate stage. x = test set (clean, then noise_* in
     order). y = exact match. One bar per translator.
   Both: y axis from 0 to 1, axis labels, a title that says what was measured, the value printed
   on each bar in dark text, n in each x tick label, a legend, light gridlines, white background.
   Each model keeps the same colour on every chart: take colours in this fixed order by model name
   from a dict, #257de0, #f47230, #00b894 (checked for colour-blind safety).
   Skip a chart, with a printed note, when it has no rows.
   `--demo` draws the same two charts from made-up numbers into results/demo_*.png with
   "DEMO DATA" in the title. It must never write results.csv or the real file names.

5. `app.py` (Streamlit): sidebar dropdowns built from models.READERS and models.TRANSLATORS, with
   models cached by st.cache_resource. Two tabs. "Photo": upload an image, save it to a temp file
   because readers take a path, run the reader then the translator. "Braille text": paste braille,
   run the translator only. Show the braille, the LaTeX source with st.code, and the rendered math
   with st.latex. Below that, show the charts in results/ if they exist, never the demo_ ones.
   A model that isn't ready shows st.warning, not a crash.

When done: run the "Before recording the demo or pushing" checks from the run-braille-eval skill,
run /code-review on the diff and fix what it finds, then give me a 5-line summary: what works, what
is stubbed for Mark, and the exact commands to demo it. Don't touch Mark's files
(models/yolo_reader.py, models/transformer_translator.py, data/generate.py).
