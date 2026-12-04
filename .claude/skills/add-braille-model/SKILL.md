---
name: add-braille-model
description: Add or swap a model in the BrailleX pipeline. Use this whenever someone wants to plug in, replace or wire up a braille reader (photo to braille) or a translator (braille to LaTeX) - connecting the YOLO reader or the transformer once weights exist, adding another baseline, or fixing model-not-ready and registry errors in evaluate.py or the app.
---

# Add or swap a model

The point of this project's design is that a model is a drop-in part: one class, one method, one
registry line. `evaluate.py`, `plots.py` and `app.py` only know the two interfaces in
`models/base.py`. If adding a model seems to need a change in any of those three files, the model
is breaking the contract. Fix the model instead, or stop and ask.

## Steps

1. **Pick the stage.** A reader implements `read(image_path: str) -> str`. A translator implements
   `translate(braille: str) -> str`. Nothing else is ever called.
2. **Create `models/<name>.py`** with one class. Do the expensive work, such as loading weights,
   once in `__init__` and not on every call.
3. **Return the canonical form**, because the eval compares strings:
   - Reader: Unicode braille, one text line per page line joined with `\n`, blank cells as U+2800.
     Turning detected boxes into ordered text (group into rows, sort left to right, wide gaps
     become blank cells) is the reader's job.
   - Translator: LaTeX in the reference style, which is SymPy `latex()` (`x^{2}`, `\frac{1}{2}`),
     with no `$` around it. Emit `?` for a cell it cannot read. It never guesses and never
     "corrects" the student's math, because the teacher has to see what the student wrote.
4. **Load weights from `weights/`** and fail clearly when they are missing, for example
   `raise FileNotFoundError("weights/best.pt not found. Download it from ...")`. Weights are
   gitignored, so the README should say where they come from.
5. **Register it** in `models/__init__.py`: one factory function that imports the class inside the
   function, and one entry in `READERS` or `TRANSLATORS`. The import stays inside the factory so
   that people who only run the lookup baseline do not need torch or ultralytics installed.
6. **Add new dependencies** to `requirements-models.txt` (model code) or `requirements.txt` (infra).
7. **Prove it plugs in** without touching the infra:
   - Translator: `python evaluate.py --stage translate --model <name> --test sample`
   - Reader: `python evaluate.py --stage vision --model <name> --test clean`
   - Then `streamlit run app.py` and check that the new name is in the dropdown.
8. For real numbers and charts, carry on with the `run-braille-eval` skill.

## Example

Registering the transformer once `weights/translator.pt` exists:

```python
# models/__init__.py
def _transformer():
    from models.transformer_translator import TransformerTranslator
    return TransformerTranslator()

TRANSLATORS = {"lookup": _lookup, "transformer": _transformer}
```

After that, `--model lookup` and `--model transformer` run through the same command and land on
the same chart. That one-word swap is the thing the demo is showing.

## Ownership

Model files belong to Mark and infra files to Caden (see AGENTS.md). In the other person's file,
limit yourself to import fixes and leave a `TODO(name)` for anything more.
