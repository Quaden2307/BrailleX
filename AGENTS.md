# BrailleX: agent guide

Photo of a blind student's braille math -> LaTeX, so a sighted teacher can mark it the same day.
This is a ~2.5 hour MVP for an interview. It is judged on engineering judgment (stack choices,
MVP vs later, clear graphs), NOT on model accuracy or polish. Keep everything small and readable.

## Pipeline and contracts (do not change these without asking)

```
photo --[Stage 1: BrailleReader]--> Unicode braille text --[Stage 2: Translator]--> LaTeX
```

- Stage 1 `BrailleReader.read(image_path) -> str`: Unicode braille, one text line per page line,
  lines joined with `\n`. A blank cell is U+2800, never an ASCII space.
- Stage 2 `Translator.translate(braille) -> str`: LaTeX math with no `$` around it.
- Interfaces live in `models/base.py`. Every model registers a name in `models/__init__.py`.
  Swapping a model = changing `--model <name>`. Nothing else changes.
- Braille code: UEB first. Nemeth later (same contracts, different data).

## Braille strings

Braille glyphs look alike, and UEB and Nemeth give the same cell different meanings, so never type
braille from memory. Write dot numbers and let `braille.py` convert them:

```
python braille.py encode "3456 1 5 235 3456 12"   # prints the UEB for 1+2
python braille.py decode "<braille text>"         # back to dot numbers, to check any string
python braille.py table                           # the UEB table (single source of truth)
```

## Data format

One JSON object per line (`.jsonl`):

`{"id": "clean-0001", "image": "data/test/images/clean/0001.png", "braille": "⠼⠁⠐⠖⠼⠃", "latex": "1+2"}`

- `braille` is always present. `image` is JSON `null` for text-only sets. `latex` is JSON `null`
  for photos that have no math answer. Image paths are relative to the repo root.
- `data/test/<name>.jsonl` are the frozen test sets. NOBODY trains on them, and nobody edits or
  regenerates one after results have been recorded against it.

| Test set | image | latex | Use |
|---|---|---|---|
| `sample` | no | yes | Smoke test, fixed at 10 checked rows (lookup scores 8/10 by design). Never charted. New cases go in another file. |
| `clean`, `faint_dots`, `ghost_dots`, `misaligned` | yes | yes | Synthetic pages, one physical error type each. |
| `real` | yes | no | The ~200 real photos. They are text braille, not math, so vision stage only. |
| `noise_05`, `noise_10`, `noise_20` | no | yes | Braille with 5/10/20% of cells corrupted. Translate stage. |

- Each stage needs two fields. `translate` reads `braille` and scores against `latex`. `vision`
  reads `image` and scores against `braille`. `e2e` reads `image` and scores against `latex`.
- The translate stage is fed the true braille, so it scores the same on every physical error set.
  Compare translators on `clean` and `noise_*`, not on `faint_dots` and friends.
- Training data goes in `data/train/` (gitignored). `data/generate.py` drops any training row whose
  LaTeX also appears in a test set.
- Test images are not in git. Synthetic ones regenerate from a fixed seed. Real ones are downloaded
  (check the dataset license before putting photos in a public repo).

## Metrics (`metrics.py`)

Both strings are normalized before scoring: braille with `braille.normalize()` (blank cells
unified, layout blanks dropped), LaTeX by removing all whitespace.

- `cer`: character error rate = total edit distance / total reference length over the whole set.
- `exact`: fraction of items where prediction == reference.
- Charts show character accuracy (1 - cer, floored at 0) for vision, because one wrong cell on a
  page makes exact match 0. They show exact match for translation, because a teacher needs the
  whole expression right.
- Reference LaTeX is in SymPy `latex()` style (`x^{2}`, `\frac{1}{2}`). Exact match is strict about
  style on purpose for the MVP.

## Commands

```
python evaluate.py --stage translate --model lookup --test sample
python evaluate.py --stage vision    --model yolo   --test faint_dots
python evaluate.py --stage e2e       --model yolo+transformer --test clean
python plots.py            # reads results/results.csv, writes results/*.png
streamlit run app.py       # upload photo, pick models, see braille + LaTeX
python -m unittest         # quick checks
```

`evaluate.py` appends one row per run to `results/results.csv`:
`timestamp,stage,model,test_set,n,cer,exact`. Only real runs go in that file. Made-up numbers never
do: `plots.py --demo` writes `results/demo_*.png` with "DEMO DATA" in the title, and nothing else.

## Ownership

- Caden (infra): `braille.py`, `models/base.py`, `models/__init__.py`,
  `models/lookup_translator.py`, `metrics.py`, `evaluate.py`, `plots.py`, `app.py`, `test_basics.py`.
- Mark (models + data): `models/yolo_reader.py`, `models/transformer_translator.py`,
  `data/generate.py`, training scripts, weights, the test sets.
- Do not edit the other person's files beyond fixing an import. Leave a `TODO(mark)` / `TODO(caden)`.

## Design rules

- Reading aid, NOT an auto-grader. Fix braille formatting/typo errors if confident.
  NEVER "fix" the student's math: a wrong answer must stay wrong in the LaTeX.
  A cell the model cannot read becomes `?` for the teacher (later: confidence scores). No guessing.
- Physical page problems (faint/ghost dots, skew) are handled in Stage 1 via training data.
- Weights (`*.pt`) and datasets stay out of git. Load from `weights/`.
- Python 3.10+, plain functions, nothing beyond `requirements.txt` (infra) and
  `requirements-models.txt` (models). Import heavy libraries inside the model that needs them, so
  the eval and app run with the lookup baseline alone.
- Prefer one obvious way. No config systems, no class hierarchies beyond the two interfaces.

## Skills

Step-by-step procedures live in `.claude/skills/<name>/SKILL.md` (in `skills/` at the repo root
until someone moves them there). Read the matching one first:

- `ueb-braille-cells`: writing, reading or checking any braille string or table entry.
- `add-braille-model`: adding or swapping a reader or translator.
- `run-braille-eval`: scoring models, refreshing charts, checking the demo before recording.

## Out of scope for the MVP

Nemeth, confidence scores, double-sided pages, 3D (Blender) synthetic data, student-error copies,
comparing LaTeX by meaning instead of by string. Mention them as "later" in the README instead of
building them.
