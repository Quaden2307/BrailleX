"""Make training and test data. TODO(mark)

Translation: SymPy random school math -> LaTeX + MathML -> MathCAT -> UEB braille, with optional
noise (flip dots, drop/merge cells). Rows are {id, image, braille, latex}, see AGENTS.md.
Vision: render synthetic pages with OpenCV, one test set per physical error type
(clean, faint_dots, ghost_dots, misaligned) into data/test/<name>.jsonl + data/test/images/.

Rules that keep the test sets frozen:
- Make test sets once, from a fixed seed, with an explicit command (for example --make-test).
  Refuse to overwrite a data/test/<name>.jsonl that already exists.
- Drop any training row whose LaTeX appears in a test set, so nothing leaks.
- MathCAT has no pip package (see requirements-models.txt). If it will not build in time, fall
  back to a small rule-based encoder for the MVP grammar. braille.py has the UEB table.
"""
raise SystemExit("data/generate.py is not built yet. TODO(mark)")
